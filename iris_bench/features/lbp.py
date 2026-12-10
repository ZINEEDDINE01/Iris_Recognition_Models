"""Uniform LBP histogram (P=8, R=1 -> 10-d)."""
from __future__ import annotations

import numpy as np
from skimage.feature import local_binary_pattern

from .base import Extractor


class LBPExtractor(Extractor):
    def __init__(self, P: int = 8, R: int = 1, **_):
        self.P, self.R, self.dim = P, R, P + 2

    def describe(self) -> str:
        return f"uniform LBP P={self.P} R={self.R} normalised histogram ({self.dim}-d)"

    def extract(self, img: np.ndarray) -> np.ndarray:
        lbp = local_binary_pattern(img, self.P, self.R, method="uniform")
        h = np.bincount(lbp.astype(np.int64).ravel(), minlength=self.dim).astype(np.float32)
        return h / (h.sum() + 1e-7)
