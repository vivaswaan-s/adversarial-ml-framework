"""One-command launcher.

    python run.py            train if needed, then serve on http://localhost:8000
    python run.py --retrain  force a fresh training run first
    python run.py --port 9000

Training runs automatically when the trained models are missing or were
created with different library versions (pickled scikit-learn models are not
portable across versions).
"""
import argparse
import os
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Windows consoles may use a legacy code page; never crash on a log symbol.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def needs_training() -> str:
    from amlf import config as C
    if not C.MODEL_PATH.exists() or not C.RESULTS_PATH.exists():
        return "trained models not found"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from amlf.framework import Framework, lib_versions
            fw = Framework.load()
        if getattr(fw, "lib_versions", None) != lib_versions():
            return f"models were trained with {getattr(fw, 'lib_versions', 'unknown')}, this machine has {lib_versions()}"
    except Exception as exc:  # corrupted or incompatible pickle
        return f"saved models could not be loaded ({type(exc).__name__})"
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrain", action="store_true", help="force retraining")
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args()

    reason = "--retrain given" if args.retrain else needs_training()
    if reason:
        print(f"[run] Training required: {reason}. This takes about 2 minutes...")
        rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "train.py")], cwd=ROOT)
        if rc != 0:
            sys.exit("[run] Training finished with failed integrity checks - not starting the server.")

    print(f"[run] Open http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
    import uvicorn
    uvicorn.run("app.main:app", host=args.host, port=args.port, app_dir=str(ROOT))


if __name__ == "__main__":
    main()
