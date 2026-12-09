"""REST API and web server for the Adversarial ML Framework.

Run:  uvicorn app.main:app --port 8000      then open http://localhost:8000
"""
import json
import queue
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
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
    """Collects timestamped log lines that the dashboard prints in its terminal.
    With a sink, every line is also pushed out the moment it is written."""

    def __init__(self, sink=None):
        self.lines, self.t0, self.sink = [], time.perf_counter(), sink

    def __call__(self, msg, level="info"):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        line = dict(t=ts, level=level, msg=msg)
        self.lines.append(line)
        if self.sink:
            self.sink(dict(type="log", **line))


def stream_job(job, *args):
    """Run job(*args, log) in a worker thread and yield NDJSON: one line per log
    message as it is written, then one final {"type": "result"} (or "error")."""
    q: queue.Queue = queue.Queue()
    log = Logger(sink=q.put)

    def work():
        try:
            q.put(dict(type="result", result=job(*args, log)))
        except Exception as exc:  # reported to the client, not swallowed
            q.put(dict(type="error", error=str(exc)))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield json.dumps(item) + "\n"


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


def _check_attack(req: AttackRequest):
    if req.attack not in ATTACK_KEYS:
        raise HTTPException(422, f"Unknown attack '{req.attack}'. Choose from {ATTACK_KEYS}.")


def _check_defense(req: DefenseRequest):
    if req.defense not in DEFENSE_KEYS:
        raise HTTPException(422, f"Unknown defense '{req.defense}'. Choose from {DEFENSE_KEYS}.")


def attack_job(req: AttackRequest, log):
    """Every line logged here states something the server just computed."""
    fw, Z0, P = STATE["fw"], STATE["Z0"], C.ATTACKS
    n = len(Z0)
    t = time.perf_counter()
    log(f"Attack set: {n} test malware samples detected by every target (clean files, before any attack)")
    if req.attack in ("FGSM", "PGD"):
        eps = req.eps if req.eps is not None else (P.fgsm_eps if req.attack == "FGSM" else P.pgd_eps)
        steps = 1 if req.attack == "FGSM" else P.pgd_steps
        log(f"Gradient source: surrogate MLP {C.MODELS.surrogate['hidden_layer_sizes']} (white-box on the surrogate, "
            f"transferred to the targets); eps = {eps:.2f} (L-inf, z-units), {steps} step(s)")
    elif req.attack == "Mimicry":
        log(f"No model access: blending each sample {P.mimicry_alpha:.0%} toward the benign training centroid")
    else:
        log(f"Black-box genetic search: population {P.gamma_pop} x {P.gamma_gens} generations "
            f"= {P.gamma_pop * P.gamma_gens} queries/sample, run separately against each target", "warn")
    res = fw.evaluate_attack(req.attack, eps=req.eps, Z0=Z0, log=log, targets=MODEL_KEYS + ["ADV"])
    p = res["perturbation"]
    log(f"Perturbation over {n} samples: {p['mean_features_changed']:.1f} features changed on average, "
        f"max |delta| = {p['max_linf']:.3f}")
    if req.attack in ("FGSM", "PGD"):
        eps_used = req.eps if req.eps is not None else (P.fgsm_eps if req.attack == "FGSM" else P.pgd_eps)
        log(f"Budget check: max |delta| {p['max_linf']:.3f} <= eps {eps_used:.2f}: "
            f"{'pass' if p['max_linf'] <= eps_used + 1e-9 else 'FAIL'}",
            "ok" if p["max_linf"] <= eps_used + 1e-9 else "err")
    elif req.attack == "GAMMA":
        bad = sum(sum(v.values()) if isinstance(v, dict) else int(v) for v in res["violations"].values())
        log(f"Constraint check: {bad} samples edit a locked feature or decrease an additive one",
            "ok" if bad == 0 else "err")
    log(f"Validity check: every adversarial vector in range and integral where required: "
        f"{'pass' if res['valid'] else 'FAIL'}", "ok" if res["valid"] else "err")
    for tk in MODEL_KEYS + ["ADV"]:
        e = res["evaded"][tk]
        log(f"Scored against {tk}: {e}/{n} evaded ({100 * e / n:.1f}%)", "ok" if e == 0 else "warn")
    log(f"Finished in {time.perf_counter() - t:.2f}s", "ok")
    return res


def defense_job(req: DefenseRequest, log):
    fw, Z0 = STATE["fw"], STATE["Z0"]
    t = time.perf_counter()
    log(f"Defense {req.defense} vs all {len(ATTACK_KEYS)} attacks on {len(Z0)} malware samples "
        f"(each attack is re-run against it)")
    out = {}
    for k in ATTACK_KEYS:
        log(f"Running {k}...")
        r = fw.evaluate_attack(k, Z0=Z0, targets=["RF", req.defense])
        out[k] = r
        log(f"{k}: {r['evaded'][req.defense]}/{r['n']} evade {req.defense} "
            f"(no defense: {r['evaded']['RF']}/{r['n']})", "ok" if r['evaded'][req.defense] == 0 else "warn")
    log(f"Finished in {time.perf_counter() - t:.2f}s", "ok")
    return out


@app.post("/api/attack")
def run_attack(req: AttackRequest):
    _check_attack(req)
    log = Logger()
    return dict(result=attack_job(req, log), log=log.lines)


@app.post("/api/attack/stream")
def stream_attack(req: AttackRequest):
    _check_attack(req)
    return StreamingResponse(stream_job(attack_job, req), media_type="application/x-ndjson")


@app.post("/api/defense")
def run_defense(req: DefenseRequest):
    _check_defense(req)
    log = Logger()
    return dict(result=defense_job(req, log), log=log.lines)


@app.post("/api/defense/stream")
def stream_defense(req: DefenseRequest):
    _check_defense(req)
    return StreamingResponse(stream_job(defense_job, req), media_type="application/x-ndjson")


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
