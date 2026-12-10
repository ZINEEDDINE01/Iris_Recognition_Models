"""Deployable end-to-end model: image file -> preprocessing -> all branches -> scaler -> PCA -> classifier -> identity."""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
from sklearn.pipeline import Pipeline

from .features import build_extractor
from .features.base import Extractor
from .models import scores_of
from .preprocess import PreprocessConfig, preprocess_array, read_gray


class IrisModel:
    """Picklable (extractors are rebuilt lazily after loading; CNN weights are the frozen ImageNet ones)."""

    def __init__(self, pre: PreprocessConfig, branch_cfgs: Dict[str, dict], sk_pipe: Pipeline, classes: np.ndarray, seed: int = 42):
        self.pre, self.branch_cfgs, self.sk_pipe, self.classes, self.seed = pre, branch_cfgs, sk_pipe, np.asarray(classes), seed
        self._ex: Optional[List[Extractor]] = None

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_ex"] = None
        return d

    @property
    def extractors(self) -> List[Extractor]:
        if self._ex is None:
            self._ex = [build_extractor(c, self.pre.img_size, self.seed) for c in self.branch_cfgs.values()]
        return self._ex

    def predict_path(self, path: str, timings: Optional[Dict[str, float]] = None):
        """Identity for one image file; if `timings` is given, accumulates per-stage seconds."""
        tick = time.perf_counter
        t = tick()
        raw = read_gray(path, self.pre.gray)
        t1 = tick()
        img, _ = preprocess_array(raw, self.pre)
        t2 = tick()
        feats = []
        stage = [("read", t1 - t), ("preprocess", t2 - t1)]
        for name, ex in zip(self.branch_cfgs, self.extractors):
            a = tick()
            feats.append(ex.extract(img))
            stage.append((f"feat:{name}", tick() - a))
        a = tick()
        x = np.concatenate(feats)[None]
        b = tick()
        z = self.sk_pipe.named_steps["scaler"].transform(x)
        z = self.sk_pipe.named_steps["pca"].transform(z)
        c = tick()
        s = scores_of(self.sk_pipe.named_steps["clf"], z)
        d = tick()
        stage += [("concat", b - a), ("scaler+pca", c - b), ("classifier", d - c)]
        if timings is not None:
            for k, v in stage:
                timings[k] = timings.get(k, 0.0) + v
        return self.classes[int(np.argmax(s[0]))]
