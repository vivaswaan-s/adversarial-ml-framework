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

    def progress(self, pct):
        """Real completion of the job's stages, drawn as the progress bar."""
        if self.sink:
            self.sink(dict(type="progress", pct=round(pct)))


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
    n, T = len(Z0), fw.targets()
    shown = MODEL_KEYS + ["ADV"]
    t = time.perf_counter()
    log.progress(3)
    log(f"Loaded framework: {len(C.FEATURE_NAMES)} features, trained on {len(fw.X_train)} samples, seed {fw.seed}")
    log(f"Attack set: {n} test malware samples detected by every target (clean files, before any attack)")
    for tk in shown:
        log(f"Clean baseline {tk}: {int(T[tk].detects(Z0).sum())}/{n} detected before the attack")
    log.progress(12)
    if req.attack in ("FGSM", "PGD"):
        eps = req.eps if req.eps is not None else (P.fgsm_eps if req.attack == "FGSM" else P.pgd_eps)
        steps = 1 if req.attack == "FGSM" else P.pgd_steps
        log(f"Threat model: gray-box transfer. Gradients come from a surrogate MLP "
            f"{C.MODELS.surrogate['hidden_layer_sizes']}, not from the targets")
        log(f"Parameters: eps = {eps:.2f} (L-inf, z-units), {steps} step(s)"
            + (f", step size {P.pgd_step_frac * eps:.3f}, random start" if req.attack == "PGD" else ""))
    elif req.attack == "Mimicry":
        log("Threat model: no model access, only benign training statistics")
        log(f"Parameters: alpha = {P.mimicry_alpha}, x' = {1 - P.mimicry_alpha:.2f}*x + {P.mimicry_alpha}*benign centroid")
    else:
        log("Threat model: black-box, only the target's output score is queried")
        log(f"Parameters: population {P.gamma_pop} x {P.gamma_gens} generations = {P.gamma_pop * P.gamma_gens} "
            f"queries/sample, lambda {P.gamma_lambda}, only additive/free features may change", "warn")
    log.progress(20)
    log(f"Running {req.attack} on {n} samples...", "warn")
    res = fw.evaluate_attack(req.attack, eps=req.eps, Z0=Z0, log=log, targets=shown)
    log.progress(60)
    for k, v in res["seconds"].items():
        log(f"Timing {k}: {v}s")
    if res.get("curve"):
        for tk, curve in res["curve"].items():
            for g in sorted({0, len(curve) // 4, len(curve) // 2, 3 * len(curve) // 4, len(curve) - 1}):
                log(f"Search vs {tk}, generation {g + 1}/{len(curve)}: mean best P(malware) = {curve[g]:.3f}")
    p = res["perturbation"]
    log(f"Perturbation over {n} samples: {p['mean_features_changed']:.1f} features changed on average, "
        f"mean L1 = {p['mean_l1']:.2f}, max |delta| = {p['max_linf']:.3f}")
    top = sorted(res["sample_delta"].items(), key=lambda kv: -abs(kv[1]))[:3]
    log("Sample #1 largest changes: " + ", ".join(f"{k} {v:+.2f}" for k, v in top if abs(v) > 1e-9))
    changed = [(k, b, a) for k, (b, a) in res["sample_raw"].items() if abs(a - b) > 1e-9]
    log(f"Sample #1 feature table: {len(changed)} of {len(C.FEATURE_NAMES)} features changed (raw value before -> after, attack rule)")
    for k, b, a in changed:
        log(f"   {k:<28} {b:>14,.2f} -> {a:>14,.2f}   [{C.FEATURE_BY_NAME[k].attack}]")
    log.progress(72)
    if req.attack in ("FGSM", "PGD"):
        eps_used = req.eps if req.eps is not None else (P.fgsm_eps if req.attack == "FGSM" else P.pgd_eps)
        ok = p["max_linf"] <= eps_used + 1e-9
        log(f"Budget check: max |delta| {p['max_linf']:.3f} <= eps {eps_used:.2f}: {'pass' if ok else 'FAIL'}",
            "ok" if ok else "err")
    elif req.attack == "GAMMA":
        bad = sum(sum(v.values()) if isinstance(v, dict) else int(v) for v in res["violations"].values())
        log(f"Constraint check: {bad} samples edit a locked feature or decrease an additive one",
            "ok" if bad == 0 else "err")
    log(f"Validity check: every adversarial vector in range and integral where required: "
        f"{'pass' if res['valid'] else 'FAIL'}", "ok" if res["valid"] else "err")
    log.progress(82)
    for i, tk in enumerate(shown):
        e = res["evaded"][tk]
        log(f"Scored against {tk}: {e}/{n} evaded ({100 * e / n:.1f}%), {n - e} still detected",
            "ok" if e == 0 else "warn")
        log.progress(82 + 12 * (i + 1) / len(shown))
    if "layered_decisions" in res:
        d = res["layered_decisions"]
        log(f"Layered system on these samples: ALLOW {d['ALLOW']}, DEFER {d['DEFER']}, BLOCK {d['BLOCK']}")
    log.progress(100)
    log(f"Finished in {time.perf_counter() - t:.2f}s", "ok")
    return res


def defense_job(req: DefenseRequest, log):
    fw, Z0 = STATE["fw"], STATE["Z0"]
    n, t = len(Z0), time.perf_counter()
    log.progress(3)
    log(f"Defense {req.defense}: {len(ATTACK_KEYS)} attacks x {n} malware samples, each attack re-run against it")
    c = STATE["results"]["clean"].get(req.defense, {})
    if "accuracy" in c:
        log(f"Clean test performance: accuracy {100 * c['accuracy']:.1f}%, FPR {100 * c['fpr']:.1f}%")
    elif "benign_allowed" in c:
        log(f"Clean test performance: {100 * c['benign_allowed']:.1f}% of benign allowed, "
            f"{100 * c['malware_blocked']:.1f}% of malware blocked")
    log(f"Clean baseline: {int(fw.targets()[req.defense].detects(Z0).sum())}/{n} attack-set samples detected before any attack")
    out = {}
    for i, k in enumerate(ATTACK_KEYS):
        log(f"[{i + 1}/{len(ATTACK_KEYS)}] Running {k}...", "warn" if k == "GAMMA" else "info")
        t1 = time.perf_counter()
        r = fw.evaluate_attack(k, Z0=Z0, targets=["RF", req.defense])
        out[k] = r
        e, base = r["evaded"][req.defense], r["evaded"]["RF"]
        log(f"{k}: perturbation mean {r['perturbation']['mean_features_changed']:.1f} features, "
            f"max |delta| {r['perturbation']['max_linf']:.2f}, valid: {'yes' if r['valid'] else 'NO'}, "
            f"{time.perf_counter() - t1:.1f}s")
        log(f"{k}: {e}/{n} evade {req.defense} (no defense: {base}/{n})", "ok" if e == 0 else "warn")
        log.progress(3 + 94 * (i + 1) / len(ATTACK_KEYS))
    worst = max(ATTACK_KEYS, key=lambda k: out[k]["evaded"][req.defense])
    log(f"Hardest attack for {req.defense}: {worst} ({out[worst]['evaded'][req.defense]}/{n})")
    log.progress(100)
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
