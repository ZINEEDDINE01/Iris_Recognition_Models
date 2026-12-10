"""Feature registry: build an Extractor from a branch config dict (see config.yaml `branches`)."""
from __future__ import annotations

import hashlib
import json
from typing import Dict

from .base import Extractor


def build_extractor(cfg: dict, img_size: int, seed: int = 42) -> Extractor:
    t = cfg["type"]
    kw = {k: v for k, v in cfg.items() if k != "type"}
    if t == "meemd":
        from .meemd import MEEMDExtractor
        return MEEMDExtractor(img_size=img_size, seed=seed, **kw)
    if t == "lbp":
        from .lbp import LBPExtractor
        return LBPExtractor(**kw)
    if t == "hog":
        from .hog import HOGExtractor
        return HOGExtractor(img_size=img_size, **kw)
    if t == "gabor":
        from .gabor import GaborExtractor
        return GaborExtractor(img_size=img_size, **kw)
    if t == "loggabor":
        from .gabor import LogGaborExtractor
        return LogGaborExtractor(img_size=img_size, **kw)
    if t == "dwt":
        from .gabor import DWTExtractor
        return DWTExtractor(**kw)
    if t == "cnn":
        from .cnn import CNNExtractor
        return CNNExtractor(img_size=img_size, **kw)
    raise ValueError(f"unknown branch type {t}")


FEATURE_VERSION = 2   # bump when extractor code changes: invalidates cached .npy features


def branch_hash(cfg: dict, img_size: int, seed: int = 42) -> str:
    """Stable short hash of a branch configuration (part of the feature cache key)."""
    return hashlib.sha1(json.dumps([cfg, img_size, seed, FEATURE_VERSION], sort_keys=True).encode()).hexdigest()[:10]
