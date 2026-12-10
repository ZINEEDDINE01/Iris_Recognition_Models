# ENVIRONMENT CHECK: run this first. It imports every dependency one by one and tells you which one is broken.
import sys, os, importlib
print("python :", sys.executable)
if sys.platform == "win32":            # make this interpreter's DLL folders visible (fixes WinError 0xc06d007f in many cases)
    for sub in ("Library\\bin", "Library\\usr\\bin", "Library\\mingw-w64\\bin", "DLLs", "Scripts", ""):
        d = os.path.join(sys.prefix, sub)
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
import numpy
print("numpy  :", numpy.__version__, "(must be 1.26.x; if 2.x you are NOT in iris_env -> select the iris_env kernel)")
bad = []
for mod in ["pandas", "scipy", "sklearn", "cv2", "skimage", "pywt", "PyEMD", "xgboost", "psutil", "yaml", "tabulate",
            "matplotlib", "joblib", "threadpoolctl", "tensorflow", "keras"]:
    try:
        m = importlib.import_module(mod)
        print(f"  OK   {mod:12s}", getattr(m, "__version__", ""))
    except Exception as e:
        bad.append(mod)
        print(f"  FAIL {mod:12s} {type(e).__name__}: {str(e)[:150]}")
if not bad:
    print("\nALL GOOD")
else:
    print(f"\nBROKEN: {bad}")
    print("Fix each with:  pip install --force-reinstall --no-deps <package>   (never let pip change numpy)")
    print("package names: PyEMD = EMD-signal, cv2 = opencv-python-headless, skimage = scikit-image, pywt = PyWavelets, yaml = pyyaml, sklearn = scikit-learn")
