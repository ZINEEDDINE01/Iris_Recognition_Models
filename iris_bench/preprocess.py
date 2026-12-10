"""Image loading and preprocessing (grayscale, CLAHE, optional Hough iris crop, resize)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)
cv2.setNumThreads(1)


@dataclass(frozen=True)
class PreprocessConfig:
    """Preprocessing options. `gray` in {gray, green, luma}; hough crop falls back to the full image."""
    img_size: int = 64
    gray: str = "gray"
    clahe: bool = False
    hough: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def read_gray(path: Path | str, mode: str = "gray") -> np.ndarray:
    """Read an image file as a 2-D uint8 array. Raises IOError if unreadable."""
    flag = cv2.IMREAD_GRAYSCALE if mode == "gray" else cv2.IMREAD_COLOR
    img = cv2.imread(str(path), flag)
    if img is None:
        raise IOError(f"cannot read image: {path}")
    if mode == "gray":
        return img
    if mode == "green":
        return img[:, :, 1].copy()                       # OpenCV is BGR
    if mode == "luma":
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"unknown gray mode {mode!r}")


def hough_crop(gray: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Crop a square around the strongest circle (iris outer boundary).

    Returns (crop, ok). On failure returns the *whole image* and ok=False so the caller can count failures.
    """
    h, w = gray.shape
    small = cv2.GaussianBlur(gray, (7, 7), 1.5)
    m = min(h, w)
    circles = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1.5, minDist=m, param1=100, param2=30,
                               minRadius=int(0.28 * m), maxRadius=int(0.5 * m))
    if circles is None:
        return gray, False
    x, y, r = [float(v) for v in circles[0, 0]]
    r = int(r)
    x0, x1 = int(x) - r, int(x) + r
    y0, y1 = int(y) - r, int(y) + r
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 0.25 * m or y1 - y0 < 0.25 * m:
        return gray, False
    return gray[y0:y1, x0:x1], True


def preprocess_array(gray: np.ndarray, cfg: PreprocessConfig) -> Tuple[np.ndarray, bool]:
    """gray uint8 (H,W) -> (img_size x img_size uint8, hough_ok). hough_ok is True when hough is disabled."""
    ok = True
    if cfg.hough:
        gray, ok = hough_crop(gray)
    if cfg.clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    out = cv2.resize(gray, (cfg.img_size, cfg.img_size), interpolation=cv2.INTER_AREA)
    return out, ok


def load_and_preprocess(path: Path | str, cfg: PreprocessConfig) -> Tuple[np.ndarray, bool]:
    """File -> preprocessed uint8 image (the first stage of the end-to-end latency)."""
    return preprocess_array(read_gray(path, cfg.gray), cfg)
