"""HOG descriptor (skimage)."""
from __future__ import annotations

import numpy as np
from skimage.feature import hog

from .base import Extractor


class HOGExtractor(Extractor):
    def __init__(self, img_size: int = 64, orientations: int = 9, cells: int = 4, **_):
        self.ppc = max(img_size // cells, 4)
        self.orientations = orientations
        nb = (img_size // self.ppc) - 1
        self.dim = nb * nb * 4 * orientations

    def describe(self) -> str:
        return f"HOG {self.orientations} orientations, {self.ppc}px cells, 2x2 blocks ({self.dim}-d)"

    def extract(self, img: np.ndarray) -> np.ndarray:
        return hog(img, orientations=self.orientations, pixels_per_cell=(self.ppc, self.ppc),
                   cells_per_block=(2, 2), feature_vector=True).astype(np.float32)
