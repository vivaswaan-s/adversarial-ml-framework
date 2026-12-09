"""API tests (FastAPI TestClient)."""
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok", "models_loaded": True}


def test_results(client):
    r = client.get("/api/results").json()
    assert r["dataset"]["num_features"] == 20 and "attacks" in r


def test_dashboard_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Adversarial ML Framework" in r.text


def test_attack_live(client):
    r = client.post("/api/attack", json={"attack": "PGD", "eps": 0.3}).json()
    assert set(r["result"]["evaded"]) == {"RF", "GB", "LR", "ADV"} and r["log"]


def _ndjson(resp):
    return [json.loads(x) for x in resp.text.splitlines() if x.strip()]


def test_attack_stream_matches_plain_endpoint(client):
    body = {"attack": "PGD", "eps": 0.3}
    msgs = _ndjson(client.post("/api/attack/stream", json=body))
    logs = [m for m in msgs if m["type"] == "log"]
    assert len(logs) >= 5 and msgs[-1]["type"] == "result"
    plain = client.post("/api/attack", json=body).json()["result"]
    assert msgs[-1]["result"]["evaded"] == plain["evaded"]  # same real numbers either way


def test_defense_stream(client):
    msgs = _ndjson(client.post("/api/defense/stream", json={"defense": "ADV"}))
    assert msgs[-1]["type"] == "result" and set(msgs[-1]["result"]) == {"FGSM", "PGD", "Mimicry", "GAMMA"}


def test_stream_rejects_bad_input(client):
    assert client.post("/api/attack/stream", json={"attack": "NOPE"}).status_code == 422
    assert client.post("/api/defense/stream", json={"defense": "NOPE"}).status_code == 422


@pytest.mark.parametrize("body", [{"attack": "NOPE"}, {"attack": "PGD", "eps": 9}, {}])
def test_attack_rejects_bad_input(client, body):
    assert client.post("/api/attack", json=body).status_code == 422


def test_defense_rejects_bad_input(client):
    assert client.post("/api/defense", json={"defense": "NOPE"}).status_code == 422


def test_scan_valid_pe(client, benign_exe):
    r = client.post("/api/scan", files={"file": ("a.exe", benign_exe)})
    assert r.status_code == 200
    assert r.json()["decision"] in {"ALLOW", "DEFER", "BLOCK"}


def test_scan_invalid_file(client):
    r = client.post("/api/scan", files={"file": ("a.txt", b"not a program")})
    assert r.status_code == 422 and "PE" in r.json()["error"]
