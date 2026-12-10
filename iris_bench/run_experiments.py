"""CLI orchestrator. Examples (see README):

  python -m iris_bench.run_experiments --dataset casia --discover-only
  python -m iris_bench.run_experiments --dataset mmu --methods all --seeds 5 --benchmark
  python -m iris_bench.run_experiments --dataset ubiris --protocol session --img-size 128 --benchmark
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import LabelEncoder

from . import datasets as D
from . import protocol as P
from .benchmark import hardware_info, measure_latency, profile_meemd
from .features import branch_hash, build_extractor
from .models import count_params, make_classifier, make_pipeline, pipe_scores, select_and_fit
from .pipeline import IrisModel
from .preprocess import PreprocessConfig, load_and_preprocess

log = logging.getLogger("iris_bench")
HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------ helpers
def load_config(path: Optional[str] = None) -> dict:
    return yaml.safe_load(open(path or HERE / "config.yaml", encoding="utf-8"))


def run_tag(a) -> str:
    t = a.dataset
    if a.img_size != 64:
        t += f"_img{a.img_size}"
    if a.label_mode != "eye":
        t += f"_{a.label_mode}"
    if a.protocol == "session":
        t += "_session"
    if a.hough:
        t += "_hough"
    if a.clahe:
        t += "_clahe"
    if a.max_images:
        t += f"_cap{a.max_images}"
    return t


def threads_env(n: int) -> None:
    import os
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(n)


def preprocess_all(df: pd.DataFrame, pre: PreprocessConfig, cache: Path, tag: str, out: Path) -> np.ndarray:
    """Preprocess every image once (cached). Reports the Hough failure rate when hough is on."""
    key = hashlib.sha1(("|".join(df.path) + json.dumps(pre.as_dict(), sort_keys=True)).encode()).hexdigest()[:10]
    f = cache / f"{tag}_imgs_{key}.npy"
    if f.exists():
        log.info("preprocess cache hit %s", f.name)
        return np.load(f)
    imgs, ok = [], []
    t0 = time.time()
    for p in df.path:
        im, o = load_and_preprocess(p, pre)
        imgs.append(im)
        ok.append(o)
    imgs = np.stack(imgs).astype(np.uint8)
    np.save(f, imgs)
    stats = {"n": len(imgs), "hough_enabled": pre.hough, "hough_failure_rate": float(1 - np.mean(ok)) if pre.hough else None,
             "seconds": time.time() - t0, "preprocess": pre.as_dict()}
    (out / "preprocess_stats.json").write_text(json.dumps(stats, indent=1))
    log.info("preprocessed %d images in %.1fs; hough failure rate: %s", len(imgs), stats["seconds"], stats["hough_failure_rate"])
    return imgs


def _extract_chunk(cfg: dict, img_size: int, seed: int, imgs: np.ndarray) -> np.ndarray:
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return build_extractor(cfg, img_size, seed).extract_batch(imgs)


def branch_features(name: str, cfg: dict, imgs: np.ndarray, img_size: int, seed: int, cache: Path, tag: str, imgs_key: str,
                    n_jobs: int) -> np.ndarray:
    """Features for one branch, cached on disk (.npy keyed by dataset + preprocessing + branch config hash)."""
    f = cache / f"{tag}_{imgs_key}_{name}_{branch_hash(cfg, img_size, seed)}.npy"
    if f.exists():
        return np.load(f)
    t0 = time.time()
    if cfg["type"] == "cnn" or n_jobs == 1:
        feats = _extract_chunk(cfg, img_size, seed, imgs) if cfg["type"] != "cnn" else build_extractor(cfg, img_size, seed).extract_batch(imgs)
    else:
        from joblib import Parallel, delayed
        chunks = np.array_split(imgs, max(n_jobs * 4, 1))
        try:
            feats = np.concatenate(Parallel(n_jobs=n_jobs, backend="loky")(delayed(_extract_chunk)(cfg, img_size, seed, c) for c in chunks if len(c)))
        except Exception as exc:                 # e.g. DLL/entry-point errors in worker processes on Windows
            log.warning("parallel extraction of %s failed (%s: %s) -> falling back to a single process (n_jobs=1)", name, type(exc).__name__, exc)
            feats = _extract_chunk(cfg, img_size, seed, imgs)
    feats = feats.astype(np.float32)
    np.save(f, feats)
    log.info("branch %-18s %s extracted in %.1fs (%.1f ms/img wall, n_jobs=%d)", name, feats.shape, time.time() - t0,
             (time.time() - t0) / len(imgs) * 1000, n_jobs)
    return feats


# ------------------------------------------------------------------ sanity checks
def sanity_checks(F: np.ndarray, y: np.ndarray, df: pd.DataFrame, splits: Dict[int, tuple], cfg: dict, out: Path) -> dict:
    """Printed + saved: disjointness, shuffled-label ~chance, same-seed determinism. Raises if one fails."""
    res = {}
    for s, (tr, te) in splits.items():
        P.assert_disjoint(tr, te, len(y))
        assert set(y[te]) <= set(y[tr]), "test class absent from train"
    res["disjoint"] = True
    seed = min(splits)
    tr, te = splits[seed]
    K = len(np.unique(y))
    rng = np.random.default_rng(seed)
    ytr_shuf = rng.permutation(y[tr])
    pipe = make_pipeline(make_classifier("logreg", seed)[0], cfg["pca_variance"], seed).fit(F[tr], ytr_shuf)
    acc = float(np.mean(pipe.classes_[np.argmax(pipe_scores(pipe, F[te]), 1)] == y[te]))
    chance = 1 / K
    thr = chance + 4 * np.sqrt(chance * (1 - chance) / len(te))
    res["shuffled_label"] = {"acc": acc, "chance": chance, "threshold": float(thr), "passed": bool(acc <= thr)}
    outs = []
    for _ in range(2):
        p, _ = select_and_fit(F[tr], y[tr], ["logreg", "rf"], seed, cfg["pca_variance"], cfg["inner_cv_folds"])
        outs.append(pipe_scores(p, F[te]))
    res["deterministic"] = bool(np.array_equal(outs[0], outs[1]))
    print("SANITY | train/test disjoint: PASS | shuffled-label acc=%.4f (chance %.4f, thr %.4f): %s | same-seed identical: %s" % (
        acc, chance, thr, "PASS" if res["shuffled_label"]["passed"] else "FAIL", "PASS" if res["deterministic"] else "FAIL"))
    (out / "sanity.json").write_text(json.dumps(res, indent=1))
    if not (res["shuffled_label"]["passed"] and res["deterministic"]):
        raise AssertionError(f"sanity check failed: {res}")
    return res


# ------------------------------------------------------------------ evaluation
def evaluate_method(method: str, branches: List[str], feats: Dict[str, np.ndarray], y: np.ndarray, splits: dict, cfg: dict,
                    classifiers: List[str], out: Path, done: set, group: str, n_jobs: int, meta: dict) -> List[dict]:
    rows = []
    X = np.concatenate([feats[b] for b in branches], axis=1)
    for seed, (tr, te) in splits.items():
        if (method, seed) in done:
            continue
        t0 = time.time()
        pipe, sel = select_and_fit(X[tr], y[tr], classifiers, seed, cfg["pca_variance"], cfg["inner_cv_folds"], n_jobs, cfg["xgb_max_classes"])
        S = pipe_scores(pipe, X[te])                       # the test set is touched exactly once, here
        m, y_pred, curves = P.recognition_metrics(S, pipe.classes_, y[te])
        np.savez_compressed(out / "curves" / f"{method}__s{seed}.npz", cmc=curves["cmc"], fpr=curves["fpr"], tpr=curves["tpr"],
                            y_true=y[te], y_pred=y_pred, te=te, classes=pipe.classes_)
        row = {"method": method, "group": group, "seed": seed, "branches": "+".join(branches), "clf": sel["clf"],
               "clf_params": json.dumps(sel["params"]), "inner_cv_acc": sel["inner_cv_acc"], "pca_dim": pipe.named_steps["pca"].n_components_,
               "in_dim": X.shape[1], "fit_sec": time.time() - t0, **meta, **m}
        rows.append(row)
        log.info("%-28s seed %d  clf=%-10s rank1=%.4f macroF1=%.4f EER=%.4f (pca %d)", method, seed, sel["clf"], m["rank1"], m["macro_f1"], m["eer"], row["pca_dim"])
    return rows


def compute_significance(out: Path, per_seed: pd.DataFrame, pairs: List[List[str]]) -> pd.DataFrame:
    """Exact McNemar per seed + paired-bootstrap CI of the accuracy difference pooled over seeds."""
    rows = []
    for a, b in pairs:
        ca, cb, ps = [], [], []
        for s in sorted(per_seed.seed.unique()):
            fa, fb = out / "curves" / f"{a}__s{s}.npz", out / "curves" / f"{b}__s{s}.npz"
            if not (fa.exists() and fb.exists()):
                continue
            za, zb = np.load(fa), np.load(fb)
            assert np.array_equal(za["te"], zb["te"]), "paired comparison needs identical test indices"
            xa, xb = za["y_true"] == za["y_pred"], zb["y_true"] == zb["y_pred"]
            ca.append(xa); cb.append(xb); ps.append(P.mcnemar_exact(xa, xb)["p"])
        if not ca:
            continue
        d, lo, hi = P.paired_bootstrap_ci(np.concatenate(ca), np.concatenate(cb))
        rows.append({"A": a, "B": b, "n_seeds": len(ca), "acc_diff_A_minus_B": d, "ci95_lo": lo, "ci95_hi": hi,
                     "mcnemar_p_median": float(np.median(ps)), "seeds_p<0.05": int(np.sum(np.array(ps) < 0.05)),
                     "note": "seeds share images (not independent): treat pooled CI as indicative"})
    df = pd.DataFrame(rows)
    df.to_csv(out / "significance.csv", index=False)
    return df


# ------------------------------------------------------------------ efficiency benchmark
def benchmark_method(method: str, branches: List[str], cfg: dict, row0: pd.Series, df: pd.DataFrame, imgs: np.ndarray, y: np.ndarray,
                     le: LabelEncoder, tr: np.ndarray, te: np.ndarray, pre: PreprocessConfig, out: Path, n_latency: int,
                     F: np.ndarray) -> List[dict]:
    """Refit the selected configuration on seed-0 train, save the bundle, measure end-to-end latency/memory/params."""
    seed = int(row0.seed)
    est, _ = make_classifier(row0.clf, seed)
    pipe = make_pipeline(est, cfg["pca_variance"], seed).set_params(**json.loads(row0.clf_params)).fit(F[tr], y[tr])
    bcfg = {b: cfg["branches"][b] for b in branches}
    model = IrisModel(pre, bcfg, pipe, le.classes_[pipe.classes_], seed)
    bdir = out / "bundles"
    bdir.mkdir(exist_ok=True)
    bundle = bdir / f"{method}.joblib"
    joblib.dump(model, bundle, compress=0)
    ex = model.extractors
    pc = count_params(pipe, ex)
    macs = [e.macs() for e in ex if e.macs() is not None]
    cnn_mb = pc["cnn"] * 4 / 2 ** 20
    size_mb = bundle.stat().st_size / 2 ** 20 + cnn_mb
    # consistency: fresh single-image path vs cached-feature batch path
    n_chk = min(40, len(te))
    paths = df.path.values
    agree = np.mean([model.predict_path(paths[i]) == le.classes_[pipe.classes_[np.argmax(pipe_scores(pipe, F[i:i + 1]), 1)[0]]] for i in te[:n_chk]])
    lat_paths = [paths[te[i % len(te)]] for i in range(max(n_latency, 200))]
    rows = []
    for th in (1, 0):
        r = measure_latency(bundle, lat_paths, th)
        rows.append({"method": method, "threads": "1" if th == 1 else "default", "clf": row0.clf, "n_latency_images": r["n_images"],
                     "lat_mean_ms": r["lat_mean_ms"], "lat_median_ms": r["lat_median_ms"], "lat_p95_ms": r["lat_p95_ms"],
                     "throughput_img_s": r["throughput_img_s"], "peak_rss_mb": r["peak_rss_mb"], "rss_after_mb": r["rss_after_mb"],
                     "cold_start_s": r["cold_start_s"], "params_total_M": pc["total"] / 1e6, "params_cnn_M": pc["cnn"] / 1e6,
                     "params_pca_M": pc["pca"] / 1e6, "params_clf_M": pc["clf"] / 1e6, "clf_param_kind": pc["clf_what"],
                     "gmacs": (sum(macs) / 1e9) if macs else float("nan"), "size_mb": size_mb, "e2e_vs_batch_agreement": float(agree),
                     "stage_ms": json.dumps(r["stage_ms"])})
        log.info("%-28s threads=%-7s mean=%.1f ms median=%.1f p95=%.1f peak=%.0f MB params=%.2fM", method, rows[-1]["threads"],
                 r["lat_mean_ms"], r["lat_median_ms"], r["lat_p95_ms"], r["peak_rss_mb"], pc["total"] / 1e6)
    return rows


# ------------------------------------------------------------------ main
def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["casia", "mmu", "iitd", "ubiris", "synthetic"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--root", default=None, help="override dataset root")
    ap.add_argument("--methods", default="all", help="comma list of method names, or 'all'")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--label-mode", choices=["eye", "subject"], default=None)
    ap.add_argument("--protocol", choices=["random", "session"], default="random")
    ap.add_argument("--classifiers", default=None, help="comma list overriding config")
    ap.add_argument("--max-images", type=int, default=None, help="smoke-test cap (whole classes are kept)")
    ap.add_argument("--hough", action="store_true")
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--discover-only", action="store_true")
    ap.add_argument("--allow-unmatched", action="store_true")
    ap.add_argument("--benchmark", action="store_true", help="end-to-end latency/memory/params for each method")
    ap.add_argument("--n-latency", type=int, default=200)
    ap.add_argument("--meemd-study", action="store_true")
    ap.add_argument("--profile-meemd", action="store_true")
    ap.add_argument("--skip-sanity", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--synthetic-dir", default=None)
    ap.add_argument("--synthetic-subjects", type=int, default=12)
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S", force=True)
    cfg = load_config(a.config)
    a.img_size = a.img_size or cfg["img_size"]
    a.label_mode = a.label_mode or cfg["label_mode"]
    n_seeds = a.seeds or cfg["n_seeds"]
    n_jobs = a.n_jobs or cfg["n_jobs"]
    classifiers = a.classifiers.split(",") if a.classifiers else cfg["classifiers"]
    seed0 = cfg["seed"]
    np.random.seed(seed0)

    # ---- Step 0: discovery -------------------------------------------------------------
    if a.dataset == "synthetic":
        sdir = Path(a.synthetic_dir or tempfile.gettempdir()) / "iris_bench_synthetic"
        from .synthetic import make_synthetic
        df = make_synthetic(sdir, n_subjects=a.synthetic_subjects, label_mode=a.label_mode)
        print("*** SYNTHETIC stand-in data: numbers below test the plumbing only and say NOTHING about real iris datasets ***")
        gray = "gray"
    else:
        if a.root:
            cfg["datasets"][a.dataset]["root"] = a.root
        root = cfg["datasets"][a.dataset]["root"]
        print(D.discover(root))
        df = D.load_dataset(a.dataset, cfg, a.label_mode, a.allow_unmatched)
        gray = cfg["datasets"][a.dataset]["gray"]
    print(D.summarize(df))
    print(f"LABEL_MODE = {a.label_mode!r}  (eye: subject+side is one identity | subject: both eyes merged)")
    if a.discover_only:
        return
    if a.protocol == "session":
        df = P.restrict_to_both_sessions(df)
        print(f"protocol=session: kept {len(df)} images / {df.label.nunique()} classes present in sessions 1 and 2")
    df = P.drop_small_classes(D.cap_classes(df, a.max_images), 2)

    tag = run_tag(a)
    out = Path(a.out) / tag
    (out / "curves").mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    (out / "hardware.json").write_text(json.dumps(hardware_info(), indent=1))
    pre = PreprocessConfig(a.img_size, gray, a.clahe, a.hough)
    imgs = preprocess_all(df, pre, cache, tag, out)
    imgs_key = hashlib.sha1(("|".join(df.path) + json.dumps(pre.as_dict(), sort_keys=True)).encode()).hexdigest()[:10]
    le = LabelEncoder().fit(df.label)
    y = le.transform(df.label)
    splits = {}
    if a.protocol == "session":
        tr, te = P.split_session(df)
        splits = {s: (tr, te) for s in range(seed0, seed0 + n_seeds)}
    else:
        splits = {s: P.split_per_class(y, s, cfg["test_frac"]) for s in range(seed0, seed0 + n_seeds)}
    print(f"classes={len(le.classes_)} images={len(df)} train/test (seed {seed0}) = {len(splits[seed0][0])}/{len(splits[seed0][1])}; "
          f"protocol={a.protocol}; seeds={list(splits)}")

    methods = cfg["methods"] if a.methods == "all" else {m: cfg["methods"][m] for m in a.methods.split(",")}
    study = cfg["meemd_study"] if a.meemd_study else []
    needed = sorted({b for br in methods.values() for b in br} | set(study))
    feats: Dict[str, np.ndarray] = {}
    for b in needed:
        try:
            feats[b] = branch_features(b, cfg["branches"][b], imgs, a.img_size, seed0, cache, tag, imgs_key, n_jobs)
        except Exception as exc:
            log.error("branch %s unavailable (%s) -> methods using it are skipped", b, exc)
    failed = [b for b in needed if b not in feats]
    methods = {m: br for m, br in methods.items() if all(b in feats for b in br)}
    if not methods:
        raise RuntimeError(f"no method can run: feature branches failed {failed}. See the ERROR lines above for the cause "
                           "(typically a broken package/DLL in the kernel's environment).")
    if failed:
        log.warning("skipped methods needing branches %s", failed)

    meta = {"dataset": a.dataset, "label_mode": a.label_mode, "img_size": a.img_size, "protocol": a.protocol,
            "n_classes": len(le.classes_), "n_images": len(df)}
    if not a.skip_sanity:
        first = next(iter(methods.values()))
        sanity_checks(np.concatenate([feats[b] for b in first], 1), y, df, splits, cfg, out)

    # ---- evaluation (resumable) ----------------------------------------------------------
    res_f = out / "per_seed.csv"
    old = pd.read_csv(res_f) if res_f.exists() else pd.DataFrame()
    done = set(zip(old.method, old.seed)) if len(old) else set()
    new = []
    for m, br in methods.items():
        new += evaluate_method(m, br, feats, y, splits, cfg, classifiers, out, done, "main", n_jobs, meta)
        pd.concat([old, pd.DataFrame(new)]).to_csv(res_f, index=False)         # checkpoint after every method
    study_cls = [c for c in cfg["study_classifiers"] if c in classifiers or True]
    for b in study:
        if b in feats:
            new += evaluate_method(f"study__{b}", [b], feats, y, splits, cfg, study_cls, out, done, "meemd_study", n_jobs, meta)
            pd.concat([old, pd.DataFrame(new)]).to_csv(res_f, index=False)
    ps = pd.concat([old, pd.DataFrame(new)]) if new else old
    ps.to_csv(res_f, index=False)
    for m, g in ps.groupby("method"):
        (out / "methods").mkdir(exist_ok=True)
        g.to_csv(out / "methods" / f"{m}.csv", index=False)

    pairs = [list(p) for p in cfg["comparisons"]] + [[f"study__{b}", "study__meemd_ref"] for b in study if b != "meemd_ref"]
    pairs += [["study__meemd_flat32", "study__meemd_ref"]] if study else []
    sig = compute_significance(out, ps, pairs)
    print(sig.to_string(index=False) if len(sig) else "no significance pairs available")

    # ---- MEEMD profiling / variants cost --------------------------------------------------
    if a.profile_meemd or a.meemd_study:
        pcfg = {b: cfg["branches"][b] for b in cfg["meemd_study"]}
        prof = pd.DataFrame(profile_meemd(imgs, pcfg, a.img_size, n_images=min(30, len(imgs)), workers=max(2, min(4, __import__("os").cpu_count() or 2)), seed=seed0))
        prof.to_csv(out / "meemd_profile.csv", index=False)
        print(prof.round(2).to_string(index=False))

    # ---- efficiency ----------------------------------------------------------------------
    if a.benchmark:
        eff_f = out / "efficiency.csv"
        eff = pd.read_csv(eff_f) if eff_f.exists() else pd.DataFrame()
        have = set(eff.method) if len(eff) else set()
        rows = []
        for m, br in methods.items():
            if m in have:
                continue
            r0 = ps[(ps.method == m) & (ps.seed == seed0)].iloc[0]
            tr, te = splits[seed0]
            Fm = np.concatenate([feats[b] for b in br], 1)
            rows += benchmark_method(m, br, cfg, r0, df, imgs, y, le, tr, te, pre, out, a.n_latency, Fm)
            pd.concat([eff, pd.DataFrame(rows)]).to_csv(eff_f, index=False)
        print("efficiency written to", eff_f)
    print("done ->", out)


if __name__ == "__main__":
    main()
