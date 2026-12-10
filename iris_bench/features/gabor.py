"""Cheap texture banks: Gabor energy, Log-Gabor energy (FFT), DWT sub-band statistics."""
from __future__ import annotations

import cv2
import numpy as np
import pywt

from .base import Extractor


class GaborExtractor(Extractor):
    """4 wavelengths x 6 orientations; per filter: mean |response| and mean energy (-> 48-d)."""

    def __init__(self, img_size: int = 64, n_scales: int = 4, n_orient: int = 6, **_):
        self.kernels = []
        for s in range(n_scales):
            lam = 4.0 * (1.6 ** s) * max(img_size / 64, 1)
            for o in range(n_orient):
                k = cv2.getGaborKernel((int(max(9, lam * 2) // 2 * 2 + 1),) * 2, sigma=0.56 * lam, theta=np.pi * o / n_orient,
                                       lambd=lam, gamma=0.5, psi=0)
                self.kernels.append((k - k.mean()).astype(np.float32))
        self.dim = 2 * len(self.kernels)

    def describe(self) -> str:
        return f"Gabor bank ({len(self.kernels)} filters) mean-abs + energy ({self.dim}-d)"

    def extract(self, img: np.ndarray) -> np.ndarray:
        x = img.astype(np.float32) / 255.0
        out = []
        for k in self.kernels:
            r = cv2.filter2D(x, cv2.CV_32F, k)
            out += [np.abs(r).mean(), (r ** 2).mean()]
        return np.asarray(out, dtype=np.float32)


class LogGaborExtractor(Extractor):
    """Frequency-domain Log-Gabor bank (4 scales x 6 orientations); per filter mean and std of magnitude (-> 48-d)."""

    def __init__(self, img_size: int = 64, n_scales: int = 4, n_orient: int = 6, **_):
        n = img_size
        fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
        rad = np.hypot(fx, fy)
        rad[0, 0] = 1.0
        theta = np.arctan2(-fy, fx)
        self.filters = []
        for s in range(n_scales):
            f0 = 0.25 / (2.0 ** s) * 1.0
            radial = np.exp(-(np.log(rad / f0) ** 2) / (2 * np.log(0.55) ** 2))
            radial[0, 0] = 0
            for o in range(n_orient):
                ang = np.pi * o / n_orient
                d = np.arctan2(np.sin(theta - ang), np.cos(theta - ang))
                spread = np.exp(-(d ** 2) / (2 * (np.pi / n_orient / 1.5) ** 2))
                self.filters.append((radial * spread).astype(np.float32))
        self.dim = 2 * len(self.filters)

    def describe(self) -> str:
        return f"Log-Gabor FFT bank ({len(self.filters)} filters) magnitude mean+std ({self.dim}-d)"

    def extract(self, img: np.ndarray) -> np.ndarray:
        F = np.fft.fft2(img.astype(np.float32) / 255.0)
        out = []
        for f in self.filters:
            m = np.abs(np.fft.ifft2(F * f))
            out += [m.mean(), m.std()]
        return np.asarray(out, dtype=np.float32)


class DWTExtractor(Extractor):
    """db4, 3 levels; per sub-band: mean |c|, std, energy (10 sub-bands -> 30-d)."""

    def __init__(self, wavelet: str = "db4", level: int = 3, **_):
        self.wavelet, self.level = wavelet, level
        self.dim = 3 * (1 + 3 * level)

    def describe(self) -> str:
        return f"DWT {self.wavelet} level {self.level} sub-band stats ({self.dim}-d)"

    def extract(self, img: np.ndarray) -> np.ndarray:
        co = pywt.wavedec2(img.astype(np.float32) / 255.0, self.wavelet, level=self.level, mode="periodization")
        bands = [co[0]] + [b for lvl in co[1:] for b in lvl]
        return np.asarray([v for b in bands for v in (np.abs(b).mean(), b.std(), (b ** 2).mean())], dtype=np.float32)
