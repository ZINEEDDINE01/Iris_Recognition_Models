"""Evaluation protocol: image-disjoint splits, sanity checks, recognition metrics, significance tests."""
from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score, roc_curve)

log = logging.getLogger(__name__)


def split_per_class(labels: np.ndarray, seed: int, test_frac: float = 0.2) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified image-disjoint split: every class keeps >=1 train and >=1 test image (classes with <2 must be removed)."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        if len(idx) < 2:
            raise ValueError(f"class {lab} has {len(idx)} image(s); remove classes with <2 images first")
        idx = rng.permutation(idx)
        n_te = int(min(max(1, round(test_frac * len(idx))), len(idx) - 1))
        te += idx[:n_te].tolist()
        tr += idx[n_te:].tolist()
    return np.sort(np.array(tr)), np.sort(np.array(te))


def split_session(df: pd.DataFrame, train_session: str = "1", test_session: str = "2") -> Tuple[np.ndarray, np.ndarray]:
    """UBIRIS.v2 protocol: train on session 1, test on session 2 (only classes present in both are kept by the caller)."""
    return (np.flatnonzero((df.session == train_session).values), np.flatnonzero((df.session == test_session).values))


def restrict_to_both_sessions(df: pd.DataFrame, a: str = "1", b: str = "2") -> pd.DataFrame:
    ok = set(df[df.session == a].label) & set(df[df.session == b].label)
    return df[df.label.isin(ok) & df.session.isin([a, b])].reset_index(drop=True)


def drop_small_classes(df: pd.DataFrame, min_images: int = 2) -> pd.DataFrame:
    n = df.groupby("label").size()
    keep = n[n >= min_images].index
    if len(keep) < len(n):
        log.warning("dropping %d classes with < %d images", len(n) - len(keep), min_images)
    return df[df.label.isin(keep)].reset_index(drop=True)


def assert_disjoint(tr: np.ndarray, te: np.ndarray, n: int) -> None:
    assert len(np.intersect1d(tr, te)) == 0, "LEAK: train/test indices overlap"
    assert len(tr) + len(te) <= n and tr.max() < n and te.max() < n


# ------------------------------------------------------------------ metrics
def eer_from_scores(S: np.ndarray, y_idx: np.ndarray) -> Dict[str, float]:
    """Genuine = score of the true class, impostor = scores of all other classes (identification scores)."""
    n, k = S.shape
    G = np.zeros((n, k), dtype=bool)
    G[np.arange(n), y_idx] = True
    fpr, tpr, _ = roc_curve(G.ravel(), S.ravel())
    fnr = 1 - tpr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return {"eer": float((fpr[i] + fnr[i]) / 2), "far_at_eer": float(fpr[i]), "frr_at_eer": float(fnr[i]),
            "auc": float(roc_auc_score(G.ravel(), S.ravel())), "_fpr": fpr, "_tpr": tpr}


def cmc(S: np.ndarray, y_idx: np.ndarray, max_rank: int = 20) -> np.ndarray:
    """Cumulative match curve, ranks 1..max_rank."""
    order = np.argsort(-S, axis=1)
    pos = np.argmax(order == y_idx[:, None], axis=1)
    return np.array([(pos < r).mean() for r in range(1, min(max_rank, S.shape[1]) + 1)])


def recognition_metrics(S: np.ndarray, classes: np.ndarray, y_true: np.ndarray) -> Tuple[Dict[str, float], np.ndarray, dict]:
    """All recognition metrics from the score matrix. Returns (metrics, y_pred, curves)."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[c] for c in y_true])
    y_pred = classes[np.argmax(S, axis=1)]
    c = cmc(S, y_idx)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    e = eer_from_scores(S, y_idx)
    m = {"rank1": accuracy_score(y_true, y_pred), "rank5": float(c[4]) if len(c) >= 5 else float(c[-1]),
         "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
         "w_precision": pw, "w_recall": rw, "w_f1": fw,
         "eer": e["eer"], "far_at_eer": e["far_at_eer"], "frr_at_eer": e["frr_at_eer"], "auc": e["auc"],
         "n_test": len(y_true), "n_classes": len(classes)}
    keep = np.unique(np.linspace(0, len(e["_fpr"]) - 1, 400).astype(int))
    return m, y_pred, {"cmc": c, "fpr": e["_fpr"][keep], "tpr": e["_tpr"][keep]}


# ------------------------------------------------------------------ paired tests
def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict[str, float]:
    """Exact (binomial) McNemar test on paired per-image correctness."""
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return {"a_only": b, "b_only": c, "p": p}


def paired_bootstrap_ci(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    """Paired bootstrap 95% CI of accuracy(A)-accuracy(B)."""
    rng = np.random.default_rng(seed)
    d = correct_a.astype(float) - correct_b.astype(float)
    bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
