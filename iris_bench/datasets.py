"""Dataset discovery and loaders.

Every loader returns a DataFrame with columns [path, subject, eye, session, label] and FAILS LOUDLY when the
folder tree does not match the layout regex in config.yaml (`layouts`). Layouts are assumptions to be confirmed
with `python -m iris_bench.run_experiments --dataset X --discover-only`.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
IMG_EXT = {".jpg", ".jpeg", ".bmp", ".png", ".tif", ".tiff"}
COLUMNS = ["path", "subject", "eye", "session", "label"]


class DatasetLayoutError(RuntimeError):
    """Folder structure differs from what the loader expects."""


def list_images(root: Path) -> list[Path]:
    """All image files under root (sorted, deterministic)."""
    if not root.exists():
        raise DatasetLayoutError(f"dataset root does not exist: {root}")
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


def discover(root: Path | str, max_dirs: int = 12, max_files: int = 6) -> str:
    """Human-readable report of the REAL folder structure (depth, extensions, sample names, counts)."""
    root = Path(root)
    files = list_images(root)
    lines = [f"root: {root}", f"image files: {len(files)}",
             f"extensions: {dict(Counter(p.suffix.lower() for p in files))}"]
    depth = Counter(len(p.relative_to(root).parts) for p in files)
    lines.append(f"path depth histogram (parts incl. filename): {dict(sorted(depth.items()))}")
    per_dir = Counter(p.parent.relative_to(root).as_posix() for p in files)
    lines.append(f"directories holding images: {len(per_dir)}; images/dir min/median/max = "
                 f"{min(per_dir.values(), default=0)}/{int(np.median(list(per_dir.values()) or [0]))}/"
                 f"{max(per_dir.values(), default=0)}")
    lines.append("sample directories:")
    for d in list(per_dir)[:max_dirs]:
        names = [p.name for p in files if p.parent.relative_to(root).as_posix() == d][:max_files]
        lines.append(f"  {d or '.'}: {per_dir[d]} files, e.g. {names}")
    top = sorted({p.relative_to(root).parts[0] for p in files})
    lines.append(f"top-level entries ({len(top)}): {top[:15]}{' ...' if len(top) > 15 else ''}")
    return "\n".join(lines)


def make_labels(df: pd.DataFrame, label_mode: str) -> pd.DataFrame:
    """Add the `label` column. eye -> subject_eye (falls back to subject if no eye info); subject -> subject."""
    df = df.copy()
    if label_mode == "subject":
        df["label"] = df["subject"].astype(str)
    elif label_mode == "eye":
        has_eye = df["eye"].astype(str).isin(["L", "R"])
        df["label"] = np.where(has_eye, df["subject"].astype(str) + "_" + df["eye"].astype(str), df["subject"].astype(str))
    else:
        raise ValueError(f"label_mode must be eye|subject, got {label_mode}")
    return df


def load_by_layout(root: Path | str, pattern: str, label_mode: str = "eye", allow_unmatched: bool = False) -> pd.DataFrame:
    """Generic loader: parse every image path with `pattern` (named groups subject, eye?, session?)."""
    root = Path(root)
    files = list_images(root)
    if not files:
        raise DatasetLayoutError(f"no image files under {root}\n{discover(root) if root.exists() else ''}")
    rx = re.compile(pattern)
    rows, bad = [], []
    for p in files:
        rel = p.relative_to(root).as_posix()
        m = rx.match(rel)
        if not m:
            bad.append(rel)
            continue
        g = m.groupdict()
        eye = (g.get("eye") or "NA")
        eye = {"left": "L", "right": "R"}.get(eye.lower(), eye.upper()) if eye != "NA" else "NA"
        rows.append((str(p), g["subject"], eye, g.get("session") or "NA"))
    if bad and not allow_unmatched:
        raise DatasetLayoutError(
            f"{len(bad)}/{len(files)} image paths do not match the assumed layout regex\n  {pattern}\n"
            f"first unmatched: {bad[:8]}\nReal structure:\n{discover(root)}\n"
            "Fix `layouts` in config.yaml (or pass --allow-unmatched to drop them).")
    if not rows:
        raise DatasetLayoutError("no file matched the layout: " + pattern)
    df = pd.DataFrame(rows, columns=["path", "subject", "eye", "session"])
    return make_labels(df, label_mode)[COLUMNS]


def summarize(df: pd.DataFrame) -> str:
    """Counts per subject / eye / session (printed by the discovery step)."""
    per_label = df.groupby("label").size()
    out = [f"images={len(df)} subjects={df.subject.nunique()} labels(classes)={df.label.nunique()}",
           f"eye counts: {df.eye.value_counts().to_dict()}",
           f"session counts: {df.session.value_counts().to_dict()}",
           f"images per class min/median/max = {per_label.min()}/{int(per_label.median())}/{per_label.max()}",
           f"images per subject min/median/max = {df.groupby('subject').size().min()}/"
           f"{int(df.groupby('subject').size().median())}/{df.groupby('subject').size().max()}",
           f"classes with <2 images (unusable for split): {(per_label < 2).sum()}"]
    return "\n".join(out)


def cap_classes(df: pd.DataFrame, max_images: Optional[int]) -> pd.DataFrame:
    """Smoke-test cap: keep whole classes (sorted) until >= max_images, so class structure is intact."""
    if not max_images:
        return df
    keep, n = [], 0
    for lab, g in df.groupby("label", sort=True):
        keep.append(lab)
        n += len(g)
        if n >= max_images:
            break
    return df[df.label.isin(keep)].reset_index(drop=True)


def load_dataset(name: str, cfg: dict, label_mode: str, allow_unmatched: bool = False) -> pd.DataFrame:
    """Load one of casia|mmu|iitd|ubiris|synthetic according to config."""
    if name == "synthetic":
        raise ValueError("use synthetic.make_synthetic(...) for the synthetic stand-in")
    root = cfg["datasets"][name]["root"]
    return load_by_layout(root, cfg["layouts"][name], label_mode, allow_unmatched)
