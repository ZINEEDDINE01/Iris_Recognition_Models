"""Efficiency measurement: hardware info, memory, end-to-end latency (subprocess per run), MEEMD profiling."""
from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import psutil

log = logging.getLogger(__name__)


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2 ** 20


def peak_rss_mb() -> float:
    """Peak resident set size of this process (Windows: peak_wset, Linux/mac: ru_maxrss)."""
    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):
        return mi.peak_wset / 2 ** 20
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 2 ** 20 if sys.platform == "darwin" else v / 1024


def hardware_info() -> Dict[str, str]:
    """CPU model, cores, RAM, OS and library versions (printed next to every timing table)."""
    cpu = platform.processor() or ""
    if platform.system() == "Linux":
        try:
            cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
        except Exception:
            pass
    info = {"cpu": cpu or platform.machine(), "cores_logical": str(psutil.cpu_count()), "cores_physical": str(psutil.cpu_count(False)),
            "ram_gb": f"{psutil.virtual_memory().total / 2 ** 30:.1f}", "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version()}
    for mod in ("numpy", "sklearn", "tensorflow", "PyEMD", "xgboost", "cv2", "skimage", "scipy"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = "not installed"
    return info


def measure_latency(bundle: Path, paths: List[str], threads: int, timeout: int = 3600) -> Dict:
    """End-to-end latency (file -> identity, batch 1) in a FRESH subprocess so peak RSS/threads are clean."""
    with tempfile.TemporaryDirectory() as d:
        pj, out = Path(d) / "paths.json", Path(d) / "out.json"
        pj.write_text(json.dumps(paths))
        cmd = [sys.executable, "-m", "iris_bench._worker", str(bundle), str(pj), str(threads), str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(Path(__file__).resolve().parent.parent))
        if r.returncode != 0 or not out.exists():
            raise RuntimeError(f"latency worker failed:\n{r.stderr[-2000:]}")
        return json.loads(out.read_text())


def profile_meemd(images: np.ndarray, branch_cfgs: Dict[str, dict], img_size: int, n_images: int = 20, workers: int = 4,
                  seed: int = 42) -> List[Dict]:
    """Per-image EEMD cost on 1 core (algorithm only) vs joblib workers (algorithm + parallel overhead).

    seq_ms = mean wall time per image running sequentially under a 1-thread BLAS limit.
    par_ms = (wall time of the whole joblib batch) / n_images. speedup = seq/par; efficiency = speedup/workers.
    """
    from joblib import Parallel, delayed
    from threadpoolctl import threadpool_limits
    from .features import build_extractor
    imgs = images[:n_images]
    rows = []
    for name, cfg in branch_cfgs.items():
        ex = build_extractor(cfg, img_size, seed)
        ex.extract(imgs[0])
        with threadpool_limits(1):
            t = time.perf_counter()
            for im in imgs:
                ex.extract(im)
            seq = (time.perf_counter() - t) / len(imgs) * 1000
        t = time.perf_counter()
        Parallel(n_jobs=workers, backend="loky")(delayed(_one)(cfg, img_size, seed, im) for im in imgs)
        par = (time.perf_counter() - t) / len(imgs) * 1000
        rows.append({"branch": name, "seq_1core_ms": seq, f"par_{workers}w_ms": par, "speedup": seq / par,
                     "efficiency": seq / par / workers, "workers": workers, "n_images": len(imgs)})
    return rows


def _one(cfg, img_size, seed, im):
    from threadpoolctl import threadpool_limits
    from .features import build_extractor
    with threadpool_limits(1):
        return build_extractor(cfg, img_size, seed).extract(im)     # includes per-task extractor construction (overhead)
