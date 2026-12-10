"""EEMD-based ("MEEMD-style") statistics and speed variants.

NAMING HONESTY: PyEMD's EEMD is *univariate*. Unless signal == 'memd' (our own noise-assisted multivariate EMD,
Rehman & Mandic style, projections on Hammersley direction vectors) this is NOT a true MEEMD. Variants:

  flat      image (S x S, e.g. 64x64) flattened row-major to ONE signal of S*S points (4096 at S=64) -> EEMD.
            This is what the published notebook really does (its docstring says "row/mean row" but the code does this).
  flat32    image resized to 32x32 (INTER_AREA) then flattened: 1024 points.
  meanrow   mean over image rows -> signal of S points (one value per column).
  rowwise   EEMD on every `row_step`-th row (S points each); IMF statistics are averaged over the rows.
  memd      rows are block-averaged to `channels` channels of S samples; one multivariate EMD over all channels
            with `n_dirs` direction vectors; IMF statistics averaged over channels.
  trials=0  plain EMD (no ensemble / no noise). trials>=1: EEMD with `noise_width` x std noise.

Features per IMF (9): mean, std, min, max, median, Q25, Q75, L1 energy, L2 energy; first `max_imf` IMFs, zero-padded
(PyEMD returns IMFs followed by the residue, which counts as the last IMF if there are fewer than max_imf).
"""
from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import argrelextrema

from .base import Extractor

log = logging.getLogger(__name__)
N_STATS = 9


def imf_stats(imfs: np.ndarray, max_imf: int) -> np.ndarray:
    """(n_imf, N) -> (max_imf*9,) float32, zero padded / truncated."""
    imfs = np.asarray(imfs, dtype=np.float64)[:max_imf]
    out = np.zeros((max_imf, N_STATS), dtype=np.float64)
    if imfs.size:
        q25, med, q75 = np.percentile(imfs, [25, 50, 75], axis=1)
        out[: len(imfs)] = np.stack([imfs.mean(1), imfs.std(1), imfs.min(1), imfs.max(1), med, q25, q75,
                                     np.abs(imfs).sum(1), (imfs ** 2).sum(1)], axis=1)
    return out.ravel().astype(np.float32)


# ------------------------------------------------------------------ univariate engines
def _decompose_1d(sig: np.ndarray, trials: int, noise_width: float, max_imf: int, seed: int, engine: str) -> np.ndarray:
    sig = np.asarray(sig, dtype=np.float64)
    if engine == "jit":
        from PyEMD.experimental.jitemd import JitEMD
        return np.atleast_2d(JitEMD(max_imf=max_imf).emd(sig))
    from PyEMD import EEMD, EMD
    try:
        if trials <= 0:
            return np.atleast_2d(EMD().emd(sig, max_imf=max_imf))
        e = EEMD(trials=trials, noise_width=noise_width, parallel=False)
        e.noise_seed(seed)
        return np.atleast_2d(e.eemd(sig, max_imf=max_imf))
    except Exception as exc:                                   # PyEMD can fail on (near-)constant signals
        log.debug("EMD failed (%s); returning zeros", exc)
        return np.zeros((0, len(sig)))


# ------------------------------------------------------------------ true multivariate EMD (optional variant)
def _hammersley(n: int, dim: int) -> np.ndarray:
    """n quasi-uniform unit direction vectors in R^dim (Hammersley set on the sphere, Rehman & Mandic 2010)."""
    if dim == 1:
        return np.ones((n, 1))
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79][: dim - 2]
    t = (np.arange(n) + 0.5) / n
    cols = [t]
    for b in primes:                                   # van der Corput sequence in base b
        seq = np.zeros(n)
        for i in range(n):
            f, r, k = 1.0, 0.0, i + 1
            while k > 0:
                f /= b
                r += f * (k % b)
                k //= b
            seq[i] = r
        cols.append(seq)
    u = np.stack(cols, 1)                              # (n, dim-1) in [0,1)
    v = np.ones((n, dim))
    # hyperspherical coordinates: first angle in [0, 2pi), the others in [0, pi]
    ang = np.pi * u
    ang[:, 0] = 2 * np.pi * u[:, 0]
    for j in range(dim):
        for k in range(j):
            v[:, j] *= np.sin(ang[:, k])
        if j < dim - 1:
            v[:, j] *= np.cos(ang[:, j])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def memd(X: np.ndarray, n_dirs: int = 16, max_imf: int = 5, max_sift: int = 8, sd_tol: float = 0.2) -> np.ndarray:
    """Multivariate EMD of X (C x N). Returns (n_imf+1, C, N); last entry is the residue; sum over axis 0 == X.

    Envelope means are computed by cubic-spline interpolation of the multichannel signal at the extrema of its
    projections on `n_dirs` direction vectors (Rehman & Mandic 2010).
    """
    C, N = X.shape
    dirs = _hammersley(n_dirs, C)
    t = np.arange(N)
    residue = X.astype(np.float64).copy()
    imfs = []
    for _ in range(max_imf):
        h = residue.copy()
        for _s in range(max_sift):
            acc, nv = np.zeros_like(h), 0
            for v in dirs:
                p = v @ h
                imax = argrelextrema(p, np.greater)[0]
                imin = argrelextrema(p, np.less)[0]
                if len(imax) < 3 or len(imin) < 3:
                    continue
                kmax = np.unique(np.r_[0, imax, N - 1])
                kmin = np.unique(np.r_[0, imin, N - 1])
                hi = CubicSpline(kmax, h[:, kmax], axis=1)(t)
                lo = CubicSpline(kmin, h[:, kmin], axis=1)(t)
                acc += (hi + lo) / 2
                nv += 1
            if nv == 0:
                break
            h_new = h - acc / nv
            sd = ((h - h_new) ** 2).sum() / ((h ** 2).sum() + 1e-12)
            h = h_new
            if sd < sd_tol:
                break
        imfs.append(h)
        residue = residue - h
        if not any(len(argrelextrema(v @ residue, np.greater)[0]) >= 3 and len(argrelextrema(v @ residue, np.less)[0]) >= 3 for v in dirs):
            break                                   # residue is (near) monotonic in every direction: stop
    imfs.append(residue)
    return np.stack(imfs)


class MEEMDExtractor(Extractor):
    """See module docstring. All parameters are explicit so every variant is reproducible and cacheable."""

    def __init__(self, img_size: int = 64, signal: str = "flat", trials: int = 10, max_imf: int = 5,
                 noise_width: float = 0.01, row_step: int = 4, channels: int = 8, n_dirs: int = 16,
                 engine: str = "pyemd", seed: int = 42, **_):
        assert signal in {"flat", "flat32", "meanrow", "rowwise", "memd"}, signal
        self.img_size, self.signal, self.trials, self.max_imf = img_size, signal, trials, max_imf
        self.noise_width, self.row_step, self.channels, self.n_dirs = noise_width, row_step, channels, n_dirs
        self.engine, self.seed = engine, seed
        self.dim = max_imf * N_STATS

    def describe(self) -> str:
        algo = "EMD" if self.trials <= 0 else f"EEMD(trials={self.trials}, noise_width={self.noise_width})"
        n = self.img_size
        sig = {"flat": f"image {n}x{n} flattened row-major -> 1 signal of {n * n} points",
               "flat32": "image resized to 32x32 then flattened -> 1 signal of 1024 points",
               "meanrow": f"mean over rows -> 1 signal of {n} points",
               "rowwise": f"every {self.row_step}-th row ({n // self.row_step} rows x {n} pts) decomposed independently; stats averaged",
               "memd": f"rows block-averaged to {self.channels} channels x {n} pts; true multivariate EMD, {self.n_dirs} directions"}[self.signal]
        tag = "true multivariate EMD" if self.signal == "memd" else "EEMD-based (MEEMD-style), univariate PyEMD"
        return f"{tag}: {sig}; {algo}, max_imf={self.max_imf}, 9 stats/IMF -> {self.dim}-d; engine={self.engine}"

    def _signals(self, img: np.ndarray):
        x = img.astype(np.float64) / 255.0
        if self.signal == "flat":
            return [x.ravel()]
        if self.signal == "flat32":
            return [cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA).ravel()]
        if self.signal == "meanrow":
            return [x.mean(axis=0)]
        if self.signal == "rowwise":
            return list(x[:: self.row_step])
        raise AssertionError

    def extract(self, img: np.ndarray) -> np.ndarray:
        if self.signal == "memd":
            x = img.astype(np.float64) / 255.0
            c = self.channels
            blocks = np.stack([b.mean(0) for b in np.array_split(x, c, axis=0)])        # (C, N)
            imfs = memd(blocks, self.n_dirs, self.max_imf)                              # (K, C, N)
            per_ch = [imf_stats(imfs[:, ch, :], self.max_imf) for ch in range(c)]
            return np.mean(per_ch, axis=0).astype(np.float32)
        feats = [imf_stats(_decompose_1d(s, self.trials, self.noise_width, self.max_imf, self.seed, self.engine),
                           self.max_imf) for s in self._signals(img)]
        return np.mean(feats, axis=0).astype(np.float32)
