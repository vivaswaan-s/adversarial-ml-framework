"""Train the complete framework and write the evaluation results.

Usage:  python scripts/train.py
Outputs: artifacts/framework.joblib  (trained models, detectors, policy)
         artifacts/results.json      (every number shown in the dashboard)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Windows consoles may use a legacy code page; never crash on a log symbol.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from amlf import config as C          # noqa: E402
from amlf.framework import Framework  # noqa: E402


def main():
    t = time.perf_counter()
    fw = Framework.build()
    results = fw.evaluate()
    fw.save()
    C.RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    passed = sum(1 for c in results["checks"] if c[1])
    print(f"[done] {passed}/{len(results['checks'])} integrity checks passed")
    for name, ok, detail in results["checks"]:
        print(f"   {'PASS' if ok else 'FAIL'}  {name}  ({detail})")
    print(f"[done] saved {C.MODEL_PATH.relative_to(C.ROOT)} and {C.RESULTS_PATH.relative_to(C.ROOT)} "
          f"in {time.perf_counter() - t:.0f}s")
    return 0 if passed == len(results["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
