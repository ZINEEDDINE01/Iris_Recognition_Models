"""iris_bench: leakage-free MEEMD iris identification efficiency benchmark."""
import os as _os
import sys as _sys

if _sys.platform == "win32":
    # Windows conda/pip DLL resolution: make the interpreter's own DLL folders visible to this process AND to
    # joblib/loky workers (they import this package first). Fixes "WinError 0xc06d007f" (entry point not found)
    # that appears when a kernel is started without the environment's Library\bin on the search path.
    for _sub in ("Library\\bin", "Library\\usr\\bin", "Library\\mingw-w64\\bin", "DLLs", "Scripts", ""):
        _d = _os.path.join(_sys.prefix, _sub)
        if _os.path.isdir(_d):
            try:
                _os.add_dll_directory(_d)
            except Exception:
                pass
            if _d not in _os.environ.get("PATH", ""):
                _os.environ["PATH"] = _d + _os.pathsep + _os.environ.get("PATH", "")
