"""Classifier zoo, leakage-free sklearn Pipelines, inner-CV selection, scoring and parameter counting."""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
log = logging.getLogger(__name__)


def make_classifier(name: str, seed: int, n_jobs: int = 1):
    """(estimator, param grid). Grids are deliberately small: they are searched by inner CV on TRAIN only."""
    if name == "logreg":
        return LogisticRegression(max_iter=2000, random_state=seed), {"clf__C": [0.1, 1.0, 10.0]}
    if name == "svm_linear":
        return SVC(kernel="linear", decision_function_shape="ovr", random_state=seed), {"clf__C": [0.1, 1.0, 10.0]}
    if name == "svm_rbf":
        return SVC(kernel="rbf", gamma="scale", decision_function_shape="ovr", random_state=seed), {"clf__C": [1.0, 10.0, 100.0]}
    if name == "knn":
        return KNeighborsClassifier(), {"clf__n_neighbors": [1, 3], "clf__weights": ["distance"]}
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=n_jobs), {"clf__max_features": ["sqrt"]}
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(256,), max_iter=400, random_state=seed), {"clf__alpha": [1e-4, 1e-2]}
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, tree_method="hist", device="cpu",
                             n_jobs=n_jobs, random_state=seed, verbosity=0), {"clf__max_depth": [4]}
    raise ValueError(f"unknown classifier {name}")


def make_pipeline(clf, pca_variance: float, seed: int) -> Pipeline:
    """StandardScaler -> PCA(variance) -> classifier. Fitting this on TRAIN only is what prevents leakage."""
    return Pipeline([("scaler", StandardScaler()),
                     ("pca", PCA(n_components=pca_variance, svd_solver="full", random_state=seed)),
                     ("clf", clf)])


def scores_of(pipe_or_clf, Z: np.ndarray) -> np.ndarray:
    """(n, n_classes) identity scores: predict_proba if available, else softmax(decision_function).
    The predicted identity everywhere in this benchmark is argmax of these scores."""
    clf = pipe_or_clf
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(Z)
    d = clf.decision_function(Z)
    d = d - d.max(1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(1, keepdims=True)


def pipe_scores(pipe: Pipeline, X: np.ndarray) -> np.ndarray:
    Z = pipe[:-1].transform(X)
    return scores_of(pipe.named_steps["clf"], Z)


def select_and_fit(X: np.ndarray, y: np.ndarray, names: List[str], seed: int, pca_variance: float, folds: int,
                   n_jobs: int = 1, xgb_max_classes: int = 100) -> Tuple[Pipeline, dict]:
    """Inner-CV model selection on the training set ONLY; returns the refit best pipeline and a selection log.

    The scaler and PCA are inside the CV pipeline, so they are re-fit per fold (no leakage inside the CV either).
    """
    n_classes = len(np.unique(y))
    min_count = np.bincount(y).min() if y.min() == 0 else min(np.unique(y, return_counts=True)[1])
    k = int(min(folds, min_count))
    log_rows, best = [], None
    for name in names:
        if name == "xgb" and n_classes > xgb_max_classes:
            log.warning("skipping xgb: %d classes > %d", n_classes, xgb_max_classes)
            continue
        est, grid = make_classifier(name, seed, n_jobs)
        pipe = make_pipeline(est, pca_variance, seed)
        t0 = time.time()
        if k >= 2:
            gs = GridSearchCV(pipe, grid, cv=StratifiedKFold(k, shuffle=True, random_state=seed), scoring="accuracy",
                              n_jobs=1, refit=False, error_score="raise")
            gs.fit(X, y)
            params, cv = gs.best_params_, float(gs.best_score_)
        else:                                                    # too few images/class for an inner CV
            params, cv = {kk: v[0] for kk, v in grid.items()}, float("nan")
        log_rows.append({"clf": name, "cv_acc": cv, "params": params, "sec": time.time() - t0})
        if best is None or (np.isnan(best[0]) and not np.isnan(cv)) or (not np.isnan(cv) and cv > best[0] + 1e-12):
            best = (cv, name, params)
        elif best is not None and np.isnan(cv) and np.isnan(best[0]):
            pass                                                  # keep the first (cheapest) when no CV is possible
    cv, name, params = best
    est, _ = make_classifier(name, seed, n_jobs)
    pipe = make_pipeline(est, pca_variance, seed).set_params(**params)
    pipe.fit(X, y)
    return pipe, {"clf": name, "params": {k_: (v if isinstance(v, (int, float, str)) else str(v)) for k_, v in params.items()},
                  "inner_cv_acc": cv, "inner_folds": k, "search": log_rows}


def count_params(pipe: Pipeline, extractors: Optional[list] = None) -> Dict[str, float]:
    """Parameter counts: CNN weights, scaler (mean+scale), PCA (components+mean), classifier (see below)."""
    sc, pca, clf = pipe.named_steps["scaler"], pipe.named_steps["pca"], pipe.named_steps["clf"]
    out = {"cnn": float(sum(e.n_params() for e in (extractors or []))),
           "scaler": float(sc.mean_.size + sc.scale_.size),
           "pca": float(pca.components_.size + pca.mean_.size)}
    if isinstance(clf, RandomForestClassifier):
        c, what = sum(t.tree_.node_count for t in clf.estimators_), "RF tree nodes"
    elif isinstance(clf, SVC):
        c, what = clf.support_vectors_.size + clf.dual_coef_.size + clf.intercept_.size, "SVM support vectors + dual coefs"
    elif isinstance(clf, LogisticRegression):
        c, what = clf.coef_.size + clf.intercept_.size, "LR weights"
    elif isinstance(clf, KNeighborsClassifier):
        c, what = clf._fit_X.size, "kNN stored training matrix"
    elif isinstance(clf, MLPClassifier):
        c, what = sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_), "MLP weights"
    else:
        try:
            c, what = len(clf.get_booster().trees_to_dataframe()), "XGB tree nodes"
        except Exception:
            c, what = 0, "?"
    out["clf"], out["clf_what"] = float(c), what
    out["total"] = out["cnn"] + out["scaler"] + out["pca"] + out["clf"]
    return out
