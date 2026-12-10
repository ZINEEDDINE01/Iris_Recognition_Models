"""Extractor interface shared by all feature branches."""
from __future__ import annotations

from typing import Optional

import numpy as np


class Extractor:
    """Stateless per-image feature extractor (so caching it before the split cannot leak)."""
    kind = "classical"          # classical | cnn
    dim: int = 0

    def extract(self, img: np.ndarray) -> np.ndarray:           # img: (S,S) uint8 -> (dim,) float32
        raise NotImplementedError

    def extract_batch(self, imgs: np.ndarray) -> np.ndarray:
        return np.stack([self.extract(i) for i in imgs]).astype(np.float32)

    def n_params(self) -> int:
        return 0

    def macs(self) -> Optional[int]:
        return None                                              # N/A for non-neural parts

    def describe(self) -> str:
        return self.__class__.__name__
