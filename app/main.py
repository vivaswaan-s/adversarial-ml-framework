"""REST API and web server for the Adversarial ML Framework.

Run:  uvicorn app.main:app --port 8000      then open http://localhost:8000
"""
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from amlf import config as C
from amlf.features import InvalidSampleError, MAX_UPLOAD_BYTES, extract_features
from amlf.framework import ATTACK_KEYS, DEFENSE_KEYS, MODEL_KEYS, Framework

STATE: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not C.MODEL_PATH.exists() or not C.RESULTS_PATH.exists():
        raise RuntimeError("Trained artifacts not found. Run:  python scripts/train.py")
    STATE["fw"] = Framework.load()
    STATE["results"] = json.loads(C.RESULTS_PATH.read_text(encoding="utf-8"))
    STATE["Z0"] = STATE["fw"].attack_set()[0]
    yield
    STATE.clear()


app = FastAPI(title="Adversarial ML Framework API", version="1.0.0", lifespan=lifespan)


class Logger:
    """Collects timestamped log lines that the dashboard prints in its terminal."""

    def __init__(self):
        self.lines, self.t0 = [], time.perf_counter()

    def __call__(self, msg, level="info"):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self.lines.append(dict(t=ts, level=level, msg=msg))


class AttackRequest(BaseModel):
    attack: str = Field(..., description="FGSM | PGD | Mimicry | GAMMA")
    eps: Optional[float] = Field(None, ge=0.0, le=2.0, description="L-inf budget for FGSM/PGD (z-units)")


class DefenseRequest(BaseModel):
    defense: str = Field(..., description="ADV | ENS | SQ | LAYERED")


@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": "fw" in STATE}


@app.get("/api/results")
def results():
    return STATE["results"]


@app.post("/api/attack")
def run_attack(req: AttackRequest):
    if req.attack not in ATTACK_KEYS:
        raise HTTPException(422, f"Unknown attack '{req.attack}'. Choose from {ATTACK_KEYS}.")
    fw, log = STATE["fw"], Logger()
    log(f"Attack set: {len(STATE['Z0'])} test malware samples detected by every target")
    t = time.perf_counter()
    res = fw.evaluate_attack(req.attack, eps=req.eps, Z0=STATE["Z0"], log=log,
                             targets=MODEL_KEYS + ["ADV"])
    log(f"Finished in {time.perf_counter() - t:.2f}s", "ok")
    return dict(result=res, log=log.lines)


@app.post("/api/defense")
def run_defense(req: DefenseRequest):
    if req.defense not in DEFENSE_KEYS:
        raise HTTPException(422, f"Unknown defense '{req.defense}'. Choose from {DEFENSE_KEYS}.")
    fw, log = STATE["fw"], Logger()
    t = time.perf_counter()
    out = {}
    for k in ATTACK_KEYS:
        r = fw.evaluate_attack(k, Z0=STATE["Z0"], targets=["RF", req.defense])
        out[k] = r
        log(f"{k}: {r['evaded'][req.defense]}/{r['n']} evade {req.defense} "
            f"(no defense: {r['evaded']['RF']}/{r['n']})", "ok" if r['evaded'][req.defense] == 0 else "warn")
    log(f"Finished in {time.perf_counter() - t:.2f}s", "ok")
    return dict(result=out, log=log.lines)


@app.post("/api/benchmark")
def run_benchmark():
    fw, log = STATE["fw"], Logger()
    t = time.perf_counter()
    out = {k: fw.evaluate_attack(k, Z0=STATE["Z0"], log=log) for k in ATTACK_KEYS}
    log(f"All {len(ATTACK_KEYS)} attacks x {len(MODEL_KEYS + DEFENSE_KEYS)} targets finished in "
        f"{time.perf_counter() - t:.1f}s", "ok")
    return dict(result=out, log=log.lines)


@app.post("/api/scan")
async def scan(file: UploadFile = File(...)):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    log = Logger()
    log(f"Received '{file.filename}' ({len(data):,} bytes) - parsed only, never executed")
    try:
        ext = extract_features(data)
    except InvalidSampleError as exc:
        log(f"Rejected: {exc}", "err")
        return JSONResponse(status_code=422, content=dict(error=str(exc), log=log.lines))
    log(f"Extracted {len(ext['features'])} static PE features")
    res = STATE["fw"].scan(ext["features"])
    log(f"Decision: {res['decision']}", "ok")
    return dict(filename=file.filename, **ext, **res, log=log.lines)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(C.ROOT / "web" / "index.html")
