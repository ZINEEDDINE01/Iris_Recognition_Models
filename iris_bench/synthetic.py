"""SYNTHETIC iris-like stand-in used ONLY to test the plumbing. Accuracies on it say nothing about real data.

Each identity has a fixed random polar texture (angular x radial sinusoids) unwarped to a disc with a pupil;
each image adds illumination change, small rotation/shift, blur and noise.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .datasets import make_labels, COLUMNS


def _identity_params(rng: np.random.Generator, k: int = 6):
    return [(rng.integers(2, 14), rng.integers(1, 6), rng.uniform(0, 2 * np.pi), rng.uniform(0.3, 1.0)) for _ in range(k)]


def render(params, rng: np.random.Generator, size: int = 160) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    cx = size / 2 + rng.normal(0, 2)
    cy = size / 2 + rng.normal(0, 2)
    dx, dy = xx - cx, yy - cy
    r = np.hypot(dx, dy) / (size / 2)
    th = np.arctan2(dy, dx) + rng.normal(0, 0.03)
    tex = np.zeros_like(r)
    for fa, fr, ph, amp in params:
        tex += amp * np.sin(fa * th + fr * 6 * r + ph)
    tex = (tex - tex.min()) / (np.ptp(tex) + 1e-6)
    pupil = np.clip((r - 0.25) * 20, 0, 1)
    iris = np.clip((0.95 - r) * 20, 0, 1)
    img = (0.15 + 0.6 * tex * pupil) * iris + 0.1 * (1 - iris)
    img = img * rng.uniform(0.8, 1.2) + rng.normal(0, 0.02, img.shape)
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), rng.uniform(0.5, 1.5))
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def make_synthetic(root: Path | str, n_subjects: int = 12, imgs_per_eye: int = 6, seed: int = 0,
                   label_mode: str = "eye", sessions: int = 2, size: int = 160) -> pd.DataFrame:
    """Write PNG files to root/<subject>/<L|R>/ and return the standard DataFrame (real files, real I/O)."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, n_subjects + 1):
        for eye in ("L", "R"):
            params = _identity_params(rng)
            d = root / f"{s:03d}" / eye
            d.mkdir(parents=True, exist_ok=True)
            for i in range(imgs_per_eye):
                p = d / f"S{s:03d}{eye}{i:02d}.png"
                if not p.exists():
                    cv2.imwrite(str(p), render(params, np.random.default_rng(rng.integers(1 << 31)), size))
                rows.append((str(p), f"{s:03d}", eye, str(1 + (i * sessions) // imgs_per_eye)))
    df = pd.DataFrame(rows, columns=["path", "subject", "eye", "session"])
    return make_labels(df, label_mode)[COLUMNS]
