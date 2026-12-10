"""Subprocess entry for latency/memory measurement. Env vars are set BEFORE numpy/TF are imported.

usage: python -m iris_bench._worker BUNDLE.joblib PATHS.json THREADS OUT.json   (THREADS 0 = library defaults)
"""
import json
import os
import sys

bundle, paths_json, threads, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
if threads > 0:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(threads)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import time  # noqa: E402
import numpy as np  # noqa: E402
import joblib  # noqa: E402
import cv2  # noqa: E402

from iris_bench.benchmark import peak_rss_mb, rss_mb  # noqa: E402

if threads > 0:
    cv2.setNumThreads(threads)
paths = json.load(open(paths_json))
rss_import = rss_mb()
model = joblib.load(bundle)
if threads > 0 and any(c["type"] == "cnn" for c in model.branch_cfgs.values()):
    from iris_bench.features.cnn import set_tf_threads
    set_tf_threads(threads)
t0 = time.perf_counter()
_ = model.extractors                      # build extractors (loads CNN weights) -- reported as cold start, not latency
cold_start_s = time.perf_counter() - t0
for p in paths[:10]:                      # warm-up (graph tracing, caches)
    model.predict_path(p)
lat, stages = [], {}
for p in paths:
    st = {}
    t = time.perf_counter()
    model.predict_path(p, st)
    lat.append((time.perf_counter() - t) * 1000)
    for k, v in st.items():
        stages[k] = stages.get(k, 0.0) + v
lat = np.array(lat)
res = {"threads": threads, "n_images": len(lat), "lat_mean_ms": float(lat.mean()), "lat_median_ms": float(np.median(lat)),
       "lat_p95_ms": float(np.percentile(lat, 95)), "throughput_img_s": float(1000.0 / lat.mean()),
       "stage_ms": {k: v / len(lat) * 1000 for k, v in stages.items()},
       "peak_rss_mb": peak_rss_mb(), "rss_after_mb": rss_mb(), "rss_after_import_mb": rss_import,
       "cold_start_s": cold_start_s}
json.dump(res, open(out, "w"))
