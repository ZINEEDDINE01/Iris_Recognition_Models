# iris_bench — leakage-free benchmark of MEEMD-based iris identification pipelines

Goal: quantify what every component of `MEEMD + LBP + CNN` **costs** (end-to-end latency, memory, params, GMACs) and what it
**buys** (Rank-1/5, macro-F1, EER, AUC) on CASIA-Iris-Interval, MMU, IITD and UBIRIS.v2, and find the best accuracy/latency trade-off.

> **Status of this repository.** The package was built and tested in a Linux cloud container that had *no access to your datasets*.
> Everything below was verified end-to-end on a clearly labelled **SYNTHETIC** stand-in (`--dataset synthetic`), which only proves the plumbing works.
> **No real-dataset accuracy or timing has been produced yet.** Run the commands in section 3 on your laptop to produce them.

## 1. Install (your conda env, do not upgrade NumPy)
```bash
conda activate iris_env
pip install -r requirements.txt   # skip what you already have; keep numpy==1.26.4, scikit-learn==1.4.2
python -m pytest -q tests         # 27 unit tests: shapes, determinism, no-leakage, loaders, metrics, MACs
```
Notebooks never use `%pip`. Use raw paths in `iris_bench/config.yaml` (`datasets:` section, already pre-filled with your folders).
Multiprocessing entry points are guarded by `if __name__ == "__main__"`; classical feature extraction workers run under `threadpool_limits(1)`.

## 2. Layout
```
iris_bench/  config.yaml  datasets.py  preprocess.py  features/{meemd,lbp,cnn,hog,gabor}.py  models.py  protocol.py
             pipeline.py  benchmark.py  _worker.py  run_experiments.py  report.py  synthetic.py
tests/       notebooks/summary.ipynb (loads results only)      results/<run>/ (CSV, report.md, figures)
```

## 3. Commands (run from the repository root, in this order)
```bash
# Step 0 - discovery: prints the REAL tree, counts per subject/eye/session; FAILS LOUDLY if the layout regex in config.yaml is wrong
python -m iris_bench.run_experiments --dataset casia  --discover-only
python -m iris_bench.run_experiments --dataset mmu    --discover-only
python -m iris_bench.run_experiments --dataset iitd   --discover-only
python -m iris_bench.run_experiments --dataset ubiris --discover-only

# Step 1 - smoke test on MMU with a capped image count (whole classes are kept)
python -m iris_bench.run_experiments --dataset mmu --max-images 100 --seeds 2 --methods meemd_only,lbp_only,ref_meemd_lbp_vgg16 --classifiers logreg,svm_rbf

# Step 2 - MEEMD profiling + speed variants (accuracy vs ms/image; 1 core vs joblib workers)
python -m iris_bench.run_experiments --dataset mmu --methods meemd_only --meemd-study --profile-meemd --seeds 5

# Step 3 - full benchmark (resumable: re-run the same command after an interruption)
python -m iris_bench.run_experiments --dataset casia --methods all --seeds 5 --benchmark
python -m iris_bench.run_experiments --dataset iitd  --methods all --seeds 5 --benchmark
python -m iris_bench.run_experiments --dataset ubiris --methods all --seeds 5 --benchmark                      # random split
python -m iris_bench.run_experiments --dataset ubiris --protocol session --methods all --seeds 5 --benchmark   # S1 -> S2
python -m iris_bench.run_experiments --dataset ubiris --img-size 128 --methods all --seeds 5 --benchmark

# Step 4 - reports (Markdown per dataset + figures) and the summary notebook
python -m iris_bench.report results/casia results/mmu results/iitd results/ubiris
jupyter nbconvert --to notebook --execute --inplace notebooks/summary.ipynb
```
Useful flags: `--label-mode subject`, `--hough`, `--clahe`, `--classifiers logreg,svm_rbf,rf`, `--n-jobs N`, `--methods a,b,c`, `--n-latency 200`.
Feature extraction is cached in `cache/*.npy` (key = dataset + preprocessing + branch config + `FEATURE_VERSION`); it is stateless per image, so caching before the split leaks nothing.

## 4. Protocol (identical for every method)
* Closed-set identification; **image-disjoint stratified split first** (every class keeps >=1 train and >=1 test image; classes with <2 images are dropped and reported), 5 seeds, mean ± std. UBIRIS `--protocol session`: train S1, test S2.
* `StandardScaler -> PCA(90 % variance) -> classifier` is a single sklearn `Pipeline` fitted on **train only**. Classifier **and** hyper-parameters are chosen by inner stratified CV on train (`models.select_and_fit`); the test split is scored once.
* Printed sanity checks (also saved to `sanity.json`): train/test disjointness, shuffled-train-label accuracy ~ 1/n_classes, identical results for two runs with the same seed.
* Paired tests (`significance.csv`): exact McNemar per seed + paired-bootstrap CI of the accuracy difference. Seeds reuse images, so the pooled CI is indicative only.
* Predicted identity = argmax of `predict_proba` (or softmax of `decision_function`); Rank-k/CMC, EER, FAR/FRR@EER, ROC-AUC use the same score matrix (genuine = true-class score, impostor = other classes).
* **No SMOTE, no augmentation before the split, no merging of left+right eyes** unless you ask for `--label-mode subject` (stated in every table).
* Recognition tables never contain mIoU; segmentation metrics are reported as N/A (Phase 2 is skipped: no ground-truth masks were provided).

## 5. Efficiency measurement
`benchmark.measure_latency` runs each method in a **fresh subprocess** (`_worker.py`): file read -> preprocessing -> every branch -> concat -> scaler -> PCA -> classifier, batch size 1,
10 warm-up images excluded, >= 200 timed images, with 1 thread (`OMP/MKL/OPENBLAS` env + TF intra/inter-op = 1) and with library-default threads. Reports mean/median/p95, img/s, per-stage ms, peak RSS (psutil / ru_maxrss;
includes the TensorFlow runtime), bundle size on disk (joblib + float32 CNN weights), parameters (CNN + scaler + PCA + classifier, with the kind of classifier count named) and analytic GMACs for CNN branches (N/A otherwise).
`e2e_vs_batch_agreement` checks that the fresh single-image path predicts the same identity as the cached-feature path.
Hardware and library versions are written to `hardware.json` and printed above every efficiency table.

## 6. MEEMD honesty
PyEMD's EEMD is univariate. `meemd_ref` = **EEMD-based (MEEMD-style)**: the 64x64 image is flattened row-major into ONE 4096-point signal (this is what the original notebook actually did, although its docstring said "mean row"),
EEMD(trials=10, noise_width=0.01), first 5 IMFs x 9 statistics = 45-d. Variants (`config.yaml: branches`): `flat32` (1024 pts), `meanrow` (64 pts), `rowwise` (each k-th row, stats averaged),
`trials` in {1,5,10}, plain EMD (`trials: 0`), and `memd` = our own noise-free **true multivariate EMD** (Rehman-Mandic style, Hammersley directions, rows block-averaged to channels). The JitEMD engine can be selected with `engine: jit` (`PyEMD.experimental.jitemd`, needs numba).
`features/meemd.py::MEEMDExtractor.describe()` prints the exact image-to-signal recipe.

## 7. Dataset notes (assumptions to confirm with `--discover-only`)
* CASIA-Iris-Interval: `NNN/L|R/S1NNNL01.jpg` (confirmed from your screenshot: 10 images in `001/L`, ~320x280 grayscale, non-square -> resizing to 64x64 slightly changes the aspect ratio for all methods alike).
* MMU, IITD, UBIRIS.v2 layouts are regex guesses in `config.yaml: layouts` and **not verified**; the loader raises `DatasetLayoutError` with the real tree if they do not match. For UBIRIS.v2 the `C<n>` token is treated as the identity (eye side unknown), session from `S<k>`.
* UBIRIS uses the green channel by default (`gray: green`).
* Hough crop (`--hough`) falls back to the full image and writes the failure rate to `preprocess_stats.json` and the report.

## 8. Runtime estimates
Not measured on your laptop. Cost drivers (per image, single core): `meemd_ref` ~4 s on your machine according to your notebook; ResNet-152/VGG16 are one-off extractions that are cached; inner CV over 7 classifiers
x 3 folds x 5 seeds x ~19 methods dominates the fitting time on datasets with hundreds of classes (XGBoost is auto-skipped above 100 classes, `xgb_max_classes`). Use `--classifiers logreg,svm_rbf,rf` and fewer `--methods` to cut time; `--n-jobs` parallelises classical extraction across images.
Memory: features are float32 and cached to disk; CNNs run in batches of 32; keep `--n-jobs` <= 3 with ~3 GB of free RAM (each loky worker imports the stack).
