"""Read-only reporting: Markdown tables + figures from results/<run>/ (no heavy compute).

usage: python -m iris_bench.report results/casia [results/mmu ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd"]
METRICS = ["rank1", "rank5", "macro_f1", "w_precision", "w_recall", "w_f1", "eer", "far_at_eer", "frr_at_eer", "auc"]


def load_run(run: Path | str) -> Dict[str, object]:
    run = Path(run)
    rd = lambda n: pd.read_csv(run / n) if (run / n).exists() else pd.DataFrame()
    js = lambda n: json.loads((run / n).read_text()) if (run / n).exists() else {}
    return {"dir": run, "per_seed": rd("per_seed.csv"), "eff": rd("efficiency.csv"), "sig": rd("significance.csv"),
            "prof": rd("meemd_profile.csv"), "hw": js("hardware.json"), "sanity": js("sanity.json"), "pre": js("preprocess_stats.json")}


def pm(g: pd.Series, pct: bool = True, nd: int = 2) -> str:
    v = g.astype(float) * (100 if pct else 1)
    return f"{v.mean():.{nd}f} ± {v.std(ddof=0):.{nd}f}"


def recognition_table(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, g in ps.groupby("method", sort=False):
        r = {"method": m, "branches": g.branches.iloc[0], "clf (mode)": g.clf.mode().iloc[0], "PCA dim": int(g.pca_dim.mean()), "seeds": len(g)}
        for k, nm in [("rank1", "Rank-1 %"), ("rank5", "Rank-5 %"), ("macro_f1", "macro-F1 %"), ("w_precision", "w-Prec %"),
                      ("w_recall", "w-Rec %"), ("w_f1", "w-F1 %"), ("eer", "EER %"), ("far_at_eer", "FAR@EER %"), ("frr_at_eer", "FRR@EER %")]:
            r[nm] = pm(g[k])
        r["AUC"] = pm(g["auc"], pct=False, nd=4)
        rows.append(r)
    return pd.DataFrame(rows)


def efficiency_table(eff: pd.DataFrame) -> pd.DataFrame:
    if eff.empty:
        return eff
    cols = ["method", "threads", "clf", "lat_mean_ms", "lat_median_ms", "lat_p95_ms", "throughput_img_s", "peak_rss_mb", "size_mb",
            "params_total_M", "params_cnn_M", "params_pca_M", "params_clf_M", "gmacs", "e2e_vs_batch_agreement"]
    return eff[cols].round({"lat_mean_ms": 1, "lat_median_ms": 1, "lat_p95_ms": 1, "throughput_img_s": 2, "peak_rss_mb": 0, "size_mb": 1,
                            "params_total_M": 3, "params_cnn_M": 3, "params_pca_M": 3, "params_clf_M": 3, "gmacs": 3})


def pareto_front(df: pd.DataFrame, x: str = "lat_ms", y: str = "acc") -> pd.Series:
    """Non-dominated: no other method is both faster-or-equal and more-accurate-or-equal (one strictly)."""
    flags = []
    for i, r in df.iterrows():
        dom = ((df[x] <= r[x]) & (df[y] >= r[y]) & ((df[x] < r[x]) | (df[y] > r[y]))).any()
        flags.append(not dom)
    return pd.Series(flags, index=df.index)


def pareto_table(ps: pd.DataFrame, eff: pd.DataFrame) -> pd.DataFrame:
    """method, accuracy, macro-F1, EER, latency (1 thread), peak MB, params M, GMACs, Pareto flag."""
    if eff.empty:
        return pd.DataFrame()
    e1 = eff[eff.threads.astype(str) == "1"].set_index("method")
    rows = []
    for m, g in ps[ps.group == "main"].groupby("method", sort=False):
        if m not in e1.index:
            continue
        e = e1.loc[m]
        rows.append({"method": m, "acc": g.rank1.mean() * 100, "acc_std": g.rank1.std(ddof=0) * 100, "macro_f1": g.macro_f1.mean() * 100,
                     "eer": g.eer.mean() * 100, "lat_ms": e.lat_mean_ms, "peak_mb": e.peak_rss_mb, "params_M": e.params_total_M,
                     "gmacs": e.gmacs})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["pareto"] = pareto_front(df)
    return df.sort_values("lat_ms").reset_index(drop=True)


def md(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt) if len(df) else "_no data_"


# ------------------------------------------------------------------ figures
def fig_pareto(par: pd.DataFrame, out: Path, title: str) -> None:
    if par.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for i, r in par.iterrows():
        ax.errorbar(r.lat_ms, r.acc, yerr=r.acc_std, fmt="o" if r.pareto else "s", color=PALETTE[0] if r.pareto else PALETTE[7],
                    ms=8 if r.pareto else 6, capsize=2, alpha=1 if r.pareto else .75)
        ax.annotate(r.method, (r.lat_ms, r.acc), fontsize=7, xytext=(4, 4), textcoords="offset points")
    f = par[par.pareto].sort_values("lat_ms")
    ax.step(f.lat_ms, f.acc, where="post", color=PALETTE[0], lw=1)
    ax.set_ylim(top=min(ax.get_ylim()[1], 101))
    ax.set_xscale("log")
    ax.set_xlabel("end-to-end latency, ms/image (log, 1 thread, batch 1)")
    ax.set_ylabel("Rank-1 accuracy % (mean ± std over seeds)")
    ax.set_title(title + " — accuracy vs latency", fontsize=10)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "fig_pareto.png", dpi=160)
    plt.close(fig)


def fig_ablation(ps: pd.DataFrame, out: Path, title: str) -> None:
    g = ps[ps.group == "main"].groupby("method", sort=False).rank1.agg(["mean", "std"]).sort_values("mean")
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(g) + 1.4))
    ax.barh(g.index, g["mean"] * 100, xerr=g["std"].fillna(0) * 100, color=PALETTE[0], capsize=2)
    ax.set_xlabel("Rank-1 accuracy % (mean ± std)")
    ax.set_title(title + " — branch combinations (ablation)", fontsize=10)
    lo = max(0, (g["mean"].min() * 100) - 10)
    ax.set_xlim(lo, 100.5)
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "fig_ablation.png", dpi=160)
    plt.close(fig)


def meemd_variants_table(ps: pd.DataFrame, prof: pd.DataFrame) -> pd.DataFrame:
    st = ps[ps.group == "meemd_study"]
    if st.empty or prof.empty:
        return pd.DataFrame()
    rows = []
    for m, g in st.groupby("method", sort=False):
        b = m.replace("study__", "")
        p = prof[prof.branch == b]
        if p.empty:
            continue
        par_col = [c for c in prof.columns if c.startswith("par_")][0]
        rows.append({"variant": b, "Rank-1 %": g.rank1.mean() * 100, "std": g.rank1.std(ddof=0) * 100, "macro-F1 %": g.macro_f1.mean() * 100,
                     "seq 1-core ms/img": p.seq_1core_ms.iloc[0], f"{par_col} (joblib)": p[par_col].iloc[0], "joblib speedup": p.speedup.iloc[0]})
    return pd.DataFrame(rows)


def fig_meemd(var: pd.DataFrame, out: Path, title: str) -> None:
    if var.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(var["seq 1-core ms/img"], var["Rank-1 %"], yerr=var["std"], fmt="o", color=PALETTE[0], capsize=2)
    for _, r in var.iterrows():
        ax.annotate(r.variant, (r["seq 1-core ms/img"], r["Rank-1 %"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("MEEMD-style feature extraction, ms/image (1 core, log)")
    ax.set_ylabel("MEEMD-only Rank-1 % (fixed small classifier set)")
    ax.set_title(title + " — MEEMD variants: accuracy vs cost", fontsize=10)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "fig_meemd_variants.png", dpi=160)
    plt.close(fig)


def _curves(run: Path, method: str) -> list:
    return [np.load(f) for f in sorted((run / "curves").glob(f"{method}__s*.npz"))]


def fig_cmc_roc(run: Path, methods: list, out: Path, title: str) -> None:
    if not methods:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    grid = np.logspace(-5, 0, 200)
    for i, m in enumerate(methods):
        cs = _curves(run, m)
        if not cs:
            continue
        L = min(len(c["cmc"]) for c in cs)
        a1.plot(range(1, L + 1), np.mean([c["cmc"][:L] for c in cs], 0) * 100, color=PALETTE[i % 10], label=m)
        a2.plot(grid, np.mean([np.interp(grid, c["fpr"], c["tpr"]) for c in cs], 0) * 100, color=PALETTE[i % 10], label=m)
    a1.set_xlabel("rank"); a1.set_ylabel("identification rate %"); a1.set_title("CMC (mean over seeds)", fontsize=10)
    a2.set_xscale("log"); a2.set_xlabel("FAR (log)"); a2.set_ylabel("1 - FRR %"); a2.set_title("ROC (genuine vs impostor scores)", fontsize=10)
    for a in (a1, a2):
        a.grid(alpha=.3)
    a2.legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_cmc_roc.png", dpi=160)
    plt.close(fig)


def fig_confusion(run: Path, method: str, out: Path, title: str) -> None:
    cs = _curves(run, method)
    if not cs:
        return
    c = cs[0]
    classes = c["classes"]
    K = len(classes)
    idx = {k: i for i, k in enumerate(classes)}
    M = np.zeros((K, K))
    for t, p in zip(c["y_true"], c["y_pred"]):
        M[idx[t], idx[p]] += 1
    M = M / np.maximum(M.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("predicted class index"); ax.set_ylabel("true class index")
    ax.set_title(f"{title}\nconfusion (row-normalised, seed 1 test set): {method}", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout()
    fig.savefig(out / "fig_confusion.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ report
def make_report(run: Path | str) -> Path:
    R = load_run(run)
    run = R["dir"]
    ps, eff = R["per_seed"], R["eff"]
    if ps.empty:
        raise SystemExit(f"no per_seed.csv in {run}")
    meta = ps.iloc[0]
    title = f"{run.name} | label={meta.label_mode} | img={meta.img_size} | protocol={meta.protocol}"
    synthetic = str(meta.dataset) == "synthetic"
    L = [f"# Results: {title}", ""]
    if synthetic:
        L += ["> **SYNTHETIC stand-in data. These numbers only test the plumbing; they say nothing about real iris datasets.**", ""]
    L += [f"Class definition (LABEL_MODE): **{meta.label_mode}**; classes = {int(meta.n_classes)}, images = {int(meta.n_images)}; "
          f"closed-set identification, image-disjoint stratified split, seeds = {ps.seed.nunique()} (mean ± std). "
          "Scaler, PCA and classifier fitted on the training split only; classifier + hyper-parameters chosen by inner CV on train; test set scored once.", ""]
    if R["pre"]:
        hr = R["pre"].get("hough_failure_rate")
        L += [f"Preprocessing: {R['pre']['preprocess']}" + (f"; Hough failure rate {hr * 100:.1f}% (fallback: full image)" if hr is not None else ""), ""]
    if R["sanity"]:
        s = R["sanity"]
        L += [f"Sanity checks: disjoint={s['disjoint']}; shuffled-label acc={s['shuffled_label']['acc']:.4f} (chance {s['shuffled_label']['chance']:.4f}, "
              f"passed={s['shuffled_label']['passed']}); same-seed determinism={s['deterministic']}", ""]
    main = ps[ps.group == "main"]
    L += ["## Recognition (identification) metrics", "", md(recognition_table(main)), "",
          "Segmentation metrics (Dice, mIoU): **N/A** — recognition models have no mask output; no ground-truth masks were used (Phase 2 not run).", ""]
    if not eff.empty:
        L += ["## Efficiency (end-to-end: image file -> predicted identity, batch size 1, warm-up excluded)", ""]
        if R["hw"]:
            L += ["Hardware/versions: " + "; ".join(f"{k}={v}" for k, v in R["hw"].items()), ""]
        L += [md(efficiency_table(eff), ".3f"), "",
              "params = CNN weights + scaler + PCA + classifier (RF: tree nodes; SVM: support vectors+dual coefs; kNN: stored training matrix). "
              "GMACs: analytic, CNN branches only (NaN = N/A for non-neural parts). size_mb = joblib bundle + float32 CNN weights. "
              "peak_rss_mb = peak resident memory of the whole measuring process (includes the TF runtime).", ""]
        par = pareto_table(ps, eff)
        L += ["## Pareto table (1 thread; `pareto=True` = not dominated in accuracy vs latency)", "", md(par), ""]
        fig_pareto(par, run, title)
        top = par[par.pareto].method.tolist()[:6] if not par.empty else []
    else:
        L += ["_Efficiency not measured for this run (use --benchmark)._", ""]
        top = []
    var = meemd_variants_table(ps, R["prof"])
    if not var.empty:
        L += ["## MEEMD variants: accuracy vs extraction cost", "", md(var), ""]
        fig_meemd(var, run, title)
    if not R["prof"].empty:
        L += ["## EEMD profiling (1 core vs joblib workers)", "", md(R["prof"]), ""]
    if not R["sig"].empty:
        L += ["## Paired significance", "", md(R["sig"], ".4f"), ""]
    fig_ablation(ps, run, title)
    best = main.groupby("method").rank1.mean().idxmax()
    cm = top or [best]
    fig_cmc_roc(run, cm if best in cm else cm + [best], run, title)
    fig_confusion(run, best, run, title)
    L += [f"Figures: fig_pareto.png, fig_ablation.png, fig_meemd_variants.png, fig_cmc_roc.png, fig_confusion.png "
          f"(confusion/ROC/CMC methods shown are chosen for display from the mean test results: best = `{best}`).", ""]
    f = run / "report.md"
    f.write_text("\n".join(L), encoding="utf-8")
    return f


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print("wrote", make_report(d))
