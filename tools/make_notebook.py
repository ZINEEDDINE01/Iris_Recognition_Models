"""Generate the single self-contained notebook Iris_Benchmark.ipynb from the iris_bench sources."""
import sys
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
FILES = ["config.yaml", "__init__.py", "preprocess.py", "datasets.py", "synthetic.py", "features/__init__.py", "features/base.py",
         "features/meemd.py", "features/lbp.py", "features/hog.py", "features/gabor.py", "features/cnn.py", "models.py", "protocol.py",
         "pipeline.py", "benchmark.py", "_worker.py", "run_experiments.py", "report.py"]
C, M = nbf.v4.new_code_cell, nbf.v4.new_markdown_cell
cells = [M("""# MEEMD iris identification — leakage-free efficiency benchmark (single notebook)

Run the cells **top to bottom**. Cell 1 writes the `iris_bench/` package next to this notebook (no `%pip`, nothing to install beyond your `iris_env`).
Then: **Step 0** dataset discovery → **Step 1** smoke test (MMU) → **Step 2** MEEMD speed study → **Step 3** full benchmark → **Step 4** tables & figures.

Protocol: split first (image-disjoint, stratified) → `StandardScaler → PCA(90%) → classifier` fitted on **train only** → classifier/hyper-parameters chosen by inner CV on train → test scored once.
Latency is measured **end to end** (image file → identity, batch 1) in a fresh subprocess, with 1 thread and default threads.
Every number comes from running this notebook; nothing is hard-coded. Results are saved in `results/<run>/` (CSV + `report.md` + PNG figures)."""),
         C((ROOT / 'tools' / 'env_check_cell.py').read_text(encoding='utf-8').rstrip()),
         C("from pathlib import Path\nimport sys\nfor d in ['iris_bench', 'iris_bench/features', 'results', 'cache']:\n    Path(d).mkdir(parents=True, exist_ok=True)\n"
           "if str(Path.cwd()) not in sys.path:\n    sys.path.insert(0, str(Path.cwd()))\nprint('working dir:', Path.cwd())")]
cells.insert(1, M("## 0. Write the package files (run once; each cell below is one source file — read or edit them if you like)"))
for f in FILES:
    cells.append(C(f"%%writefile iris_bench/{f}\n" + (ROOT / "iris_bench" / f).read_text(encoding="utf-8").rstrip("\n")))

cells += [M("## 1. Configuration — edit this cell"),
C('''# ------------------------------------------------------------------ EDIT HERE
DATASETS_DIR = r"C:\\Users\\Lenovo\\Desktop\\MEEMD MODEL\\Datasets"
ROOTS = {                                   # folder of each dataset (raw strings)
    "casia":  DATASETS_DIR + r"\\CASIA-Iris-Interval",
    "mmu":    DATASETS_DIR + r"\\MMU-Iris-Database",
    "iitd":   DATASETS_DIR + r"\\IITD",
    "ubiris": DATASETS_DIR + r"\\UBIRIS.v2",
}
SEEDS = 5                                   # seeds per method (mean ± std)
LABEL_MODE = "eye"                          # "eye" (subject+side = 1 identity) or "subject"
CLASSIFIERS = "logreg,svm_linear,svm_rbf,knn,rf,mlp,xgb"   # inner CV picks the best on TRAIN only; shorten to go faster, e.g. "logreg,svm_rbf,rf"
N_JOBS = 1                                  # 1 = run in this process (most robust). 2-3 = parallel workers (faster MEEMD, more RAM)
N_LATENCY = 200                             # images timed per method (>= 200)
RUN_SELF_TEST = False                       # True = run the whole chain on SYNTHETIC images (plumbing check only; accuracies are meaningless)
# ----------------------------------------------------------------------------
import os, logging
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from iris_bench.run_experiments import main as bench
def run(dataset, *extra):
    """Run one CLI invocation inside the notebook."""
    args = ["--dataset", dataset, "--label-mode", LABEL_MODE, "--seeds", str(SEEDS), "--n-jobs", str(N_JOBS), "--classifiers", CLASSIFIERS,
            "--n-latency", str(N_LATENCY)] + list(extra)
    if dataset != "synthetic":
        args += ["--root", ROOTS[dataset]]
    bench(args)
print("configured; LABEL_MODE =", LABEL_MODE)'''),
M("## Optional self-test on SYNTHETIC images (checks that everything runs on your machine; do not read anything into its accuracy)"),
C('''if RUN_SELF_TEST:
    run("synthetic", "--methods", "meemd_only,lbp_only,ref_meemd_lbp_vgg16,fast_meemd_lbp_mobilenet", "--seeds", "2", "--classifiers", "logreg,svm_rbf",
        "--meemd-study", "--benchmark", "--n-latency", "30", "--synthetic-dir", "synthetic_data")'''),
M("## Step 0 — dataset discovery (real folder tree, counts per subject/eye/session; fails loudly if the layout differs)\nIf a dataset raises `DatasetLayoutError`, read the printed real structure and fix the regex in `iris_bench/config.yaml` (`layouts:`) — then re-run cell 'config.yaml'."),
C('''for ds in ["casia", "mmu", "iitd", "ubiris"]:
    print("=" * 30, ds, "=" * 30)
    try:
        run(ds, "--discover-only")
    except Exception as e:
        print(f"!! {ds}: {type(e).__name__}: {e}")'''),
M("## Step 1 — smoke test on MMU (capped to ~100 images)"),
C('''run("mmu", "--max-images", "100", "--seeds", "2", "--methods", "meemd_only,lbp_only,ref_meemd_lbp_vgg16", "--classifiers", "logreg,svm_rbf")'''),
M("## Step 2 — MEEMD profiling and speed variants (accuracy vs ms/image; 1 core vs joblib workers)"),
C('''run("mmu", "--methods", "meemd_only", "--meemd-study", "--profile-meemd")
import pandas as pd; display(pd.read_csv("results/mmu/meemd_profile.csv").round(2))'''),
M("## Step 3 — full benchmark (resumable: if interrupted, just re-run the cell). Set the flags to choose what to run."),
C('''RUN = {"mmu": True, "casia": True, "iitd": True, "ubiris": True, "ubiris_session": True, "ubiris_img128": False}
if RUN["mmu"]:            run("mmu",    "--methods", "all", "--meemd-study", "--benchmark")
if RUN["casia"]:          run("casia",  "--methods", "all", "--meemd-study", "--benchmark")
if RUN["iitd"]:           run("iitd",   "--methods", "all", "--meemd-study", "--benchmark")
if RUN["ubiris"]:         run("ubiris", "--methods", "all", "--meemd-study", "--benchmark")
if RUN["ubiris_session"]: run("ubiris", "--protocol", "session", "--methods", "all", "--benchmark")   # train session 1 -> test session 2
if RUN["ubiris_img128"]:  run("ubiris", "--img-size", "128", "--methods", "all", "--benchmark")'''),
M("## Step 4 — tables and figures (reads results only)"),
C('''from pathlib import Path
from IPython.display import display, Markdown, Image
import pandas as pd
from iris_bench import report as R
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
runs = sorted(d for d in Path("results").iterdir() if (d / "per_seed.csv").exists())
for d in runs:
    R.make_report(d)
    run_ = R.load_run(d); ps, eff = run_["per_seed"], run_["eff"]; meta = ps.iloc[0]
    display(Markdown(f"## {d.name} — label_mode=**{meta.label_mode}**, img={meta.img_size}, protocol={meta.protocol}, classes={int(meta.n_classes)}"
                     + ("  \\n**SYNTHETIC data: plumbing test only**" if meta.dataset == "synthetic" else "")))
    display(Markdown("**Recognition (mean ± std over seeds)**")); display(R.recognition_table(ps[ps.group == "main"]))
    if not eff.empty:
        print(run_["hw"]); display(Markdown("**Efficiency, end-to-end, batch 1**")); display(R.efficiency_table(eff))
        display(Markdown("**Pareto table (1 thread)**")); display(R.pareto_table(ps, eff))
    v = R.meemd_variants_table(ps, run_["prof"])
    if not v.empty: display(Markdown("**MEEMD variants**")); display(v)
    if not run_["sig"].empty: display(Markdown("**Paired significance**")); display(run_["sig"])
    for f in ["fig_pareto", "fig_ablation", "fig_meemd_variants", "fig_cmc_roc", "fig_confusion"]:
        p = d / f"{f}.png"
        if p.exists(): display(Image(filename=str(p)))'''),
M("## Notes\n* PyEMD EEMD is univariate: `meemd_*` branches are *EEMD-based (MEEMD-style)*; only `meemd_memd` is a true multivariate EMD. Exact signal recipes: `MEEMDExtractor.describe()`.\n"
  "* Recognition tables have no mIoU (N/A). Phase-2 segmentation was not run (no masks).\n* Small test sets (few images per class) → wide std; read the paired-significance table before claiming a difference.")]
nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = ROOT / "Iris_Benchmark.ipynb"
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
