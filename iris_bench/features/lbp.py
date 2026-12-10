"""Uniform LBP histogram (P=8, R=1 -> 10-d). Uses scikit-image; falls back to a NumPy implementation if skimage cannot be imported."""
from __future__ import annotations

import logging

import numpy as np

from .base import Extractor

log = logging.getLogger(__name__)
try:
    from skimage.feature import local_binary_pattern as _skimage_lbp
except Exception as _exc:                                   # ImportError or a broken DLL (OSError / WinError)
    _skimage_lbp = None
    log.warning("scikit-image unavailable (%s: %s) -> using the NumPy LBP fallback", type(_exc).__name__, _exc)


def lbp_uniform_numpy(img: np.ndarray, P: int = 8, R: float = 1.0) -> np.ndarray:
    """Uniform rotation-invariant LBP codes (0..P+1), bilinear-interpolated circular neighbours, zero padding (skimage convention)."""
    x = img.astype(np.float64)
    h, w = x.shape
    pad = int(np.ceil(R)) + 1
    xp = np.pad(x, pad, mode="constant")
    yy, xx = np.mgrid[:h, :w]
    bits = np.zeros((P, h, w), dtype=np.int8)
    for k in range(P):
        dy, dx = -R * np.sin(2 * np.pi * k / P), R * np.cos(2 * np.pi * k / P)
        fy, fx = np.floor(dy), np.floor(dx)
        ty, tx = dy - fy, dx - fx
        y0, x0 = yy + pad + int(fy), xx + pad + int(fx)
        v = ((1 - ty) * (1 - tx) * xp[y0, x0] + (1 - ty) * tx * xp[y0, x0 + 1] +
             ty * (1 - tx) * xp[y0 + 1, x0] + ty * tx * xp[y0 + 1, x0 + 1])
        bits[k] = (np.round(v, 5) - x >= 0)
    trans = np.zeros((h, w), dtype=np.int8)
    for k in range(P):
        trans += (bits[k] != bits[(k + 1) % P])
    return np.where(trans <= 2, bits.sum(0), P + 1).astype(np.int64)


class LBPExtractor(Extractor):
    def __init__(self, P: int = 8, R: int = 1, **_):
        self.P, self.R, self.dim = P, R, P + 2

    def describe(self) -> str:
        return f"uniform LBP P={self.P} R={self.R} normalised histogram ({self.dim}-d)" + ("" if _skimage_lbp else " [numpy fallback]")

    def extract(self, img: np.ndarray) -> np.ndarray:
        codes = _skimage_lbp(img, self.P, self.R, method="uniform") if _skimage_lbp else lbp_uniform_numpy(img, self.P, self.R)
        h = np.bincount(codes.astype(np.int64).ravel(), minlength=self.dim).astype(np.float32)
        return h / (h.sum() + 1e-7)
