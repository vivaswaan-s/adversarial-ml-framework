# Adversarial Attack and Defence Framework for ML Malware Classifiers

Capstone Project (BCY705, Phase 2) — Department of CSE (Cyber Security), Dayananda Sagar Academy of Technology and Management.

A working system that trains malware classifiers on **real Windows PE data**, attacks them with four evasion attacks, defends them with four defenses (including the layered architecture of report Chapter 4), and lets a user **scan a real `.exe`/`.dll`** through the whole pipeline in a web dashboard.

Every number on the dashboard is produced by the code in this repository. Nothing is hard-coded.

---

## Quick start

```bash
git clone <this repo> && cd adversarial-ml-framework
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Open **http://localhost:8000**.

`run.py` trains the models on first launch (about 2 minutes), then starts the server. It retrains on its own when the saved models were created with a different scikit-learn version. Use `python run.py --retrain` to force a fresh run.

Run the test suite (TC01–TC10 from report Table 6.1, plus API and reproducibility tests):

```bash
pytest -v
```

Requirements: Python 3.10 or newer. No GPU and no paid services are needed.

Step-by-step setup for another machine (Windows, macOS, Linux), a dashboard test checklist and troubleshooting: [`docs/RUNNING.md`](docs/RUNNING.md).

---

## What the system does

| Layer (report Ch. 4) | Implementation | Code |
|---|---|---|
| Representation | 20 static PE header features, reproduced from a file with `pefile` using the ClaMP definitions | `amlf/features.py`, `amlf/data.py` |
| Base detection | Random Forest, Gradient Boosting, Logistic Regression; adversarially trained RF as the hardened model | `amlf/models.py`, `amlf/defenses.py` |
| Adversarial attack analysis | FGSM, PGD-40 (gray-box transfer), Mimicry (black-box, 0 queries), GAMMA-style constrained genetic search (black-box, queries) | `amlf/attacks.py` |
| Defenses | Adversarial training, soft-vote ensemble, feature squeezing | `amlf/defenses.py` |
| Auxiliary detection | Isolation Forest anomaly + model disagreement + squeezing shift | `amlf/detector.py` |
| Decision policy | ALLOW / DEFER / BLOCK | `amlf/detector.py` |
| Evaluation & feedback | Clean metrics, attack × defense benchmark, ε-sweep, stress test, integrity checks | `amlf/framework.py` |
| Interface | FastAPI REST API + dashboard | `app/main.py`, `web/index.html` |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design and [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for what the system does **not** claim.

## Dataset

**ClaMP** (Classification of Malware with PE headers), integrated feature set: 5,210 Windows PE files (2,722 malware, 2,488 benign). Benign files were collected from fresh Windows XP/7 installations; malware labels come from VirusTotal.

- Source: https://github.com/urwithajit9/ClaMP (the author states no licence is required for reuse; please cite).
- A. Kumar, K. S. Kuppusamy, G. Aghila, "A learning model to detect maliciousness of portable executable using integrated feature set", *Journal of King Saud University – Computer and Information Sciences*, 31(2), 2019.

Preprocessing: 3 exact duplicate rows are removed (5,207 remain). The data is split 60/20/20 into train/validation/test, stratified, with seed 42. The validation set is used only to calibrate detector thresholds. Byte-size features are log-transformed and every feature is standardised.

## Results (seed 42, held-out test set)

Clean performance (n = 1,042):

| Model | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|
| Random Forest | 98.5% | 98.5% | 98.5% | 98.5% | 1.6% | 0.999 |
| Gradient Boosting | 97.8% | 97.8% | 98.0% | 97.9% | 2.4% | 0.998 |
| Logistic Regression | 94.8% | 94.9% | 95.2% | 95.0% | 5.6% | 0.985 |
| Adversarially trained RF | 98.3% | 98.2% | 98.5% | 98.3% | 2.0% | 0.999 |
| Ensemble (soft vote) | 97.9% | 98.2% | 97.8% | 98.0% | 2.0% | 0.998 |
| RF + feature squeezing | 96.6% | 95.0% | 98.7% | 96.8% | 5.6% | — |

Evasion rate: the share of the 513 test malware files (all detected by every model before the attack) that get through after the attack.

| Attack | RF | GB | LR | Adv. training | Ensemble | Feat. squeezing | Layered |
|---|---|---|---|---|---|---|---|
| FGSM (ε = 0.3) | 1.4% | 0.8% | 3.1% | 0.0% | 0.4% | 1.2% | 0.0% |
| PGD-40 (ε = 0.5) | 2.9% | 3.3% | 6.6% | 0.2% | 1.4% | 2.5% | 0.0% |
| Mimicry | 8.4% | 9.0% | 0.6% | 0.6% | 8.2% | 2.5% | 0.2% |
| GAMMA-style (720 queries) | 35.3% | 26.7% | 83.2% | 13.6% | 60.2% | 26.7% | 0.0% |

Layered system (Chapter 4):
- On clean test files it allows 86.3% of benign files, defers 11.6% for analysis and blocks 2.0%. It blocks 98.5% of malware.
- Stress test with 4× the query budget (2,880 queries per sample): **0.8%** of samples get through the layered system, against 25.3% for the adversarially trained RF alone.

Key findings:
1. Query-based black-box attacks are far more effective than gradient-transfer attacks against tree models.
2. Adversarial training cuts GAMMA-style evasion from 35.3% to 13.6% at almost no clean-accuracy cost (−0.2 pp).
3. A soft-vote ensemble is **worse** than its best member under query attacks (60.2%), because the weakest member (LR) drags the vote.
4. The layered policy gives the strongest robustness. Its cost is the defer rate on benign files.

The training script prints 9 integrity checks, all passing: no train/test overlap, attack budgets respected on every sample, locked features never modified, every adversarial vector valid, and so on.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness check |
| GET | `/api/results` | Stored evaluation results (`artifacts/results.json`) |
| POST | `/api/attack` `{"attack": "PGD", "eps": 0.5}` | Run one attack live against RF, GB, LR and the adversarially trained RF |
| POST | `/api/attack/stream` (same body) | Same attack, streamed as NDJSON: one log line as the server writes it, progress updates, then the result |
| POST | `/api/defense` `{"defense": "LAYERED"}` | Re-run all four attacks against one defense |
| POST | `/api/defense/stream` (same body) | Same defense run, streamed live (this is what the dashboard uses) |
| POST | `/api/benchmark` | Re-run the full attack × defense benchmark (about a minute) |
| POST | `/api/scan` (multipart `file`) | Parse a PE file and return features, model scores, auxiliary signals and the ALLOW/DEFER/BLOCK decision |

Interactive API docs: http://localhost:8000/docs

## Project structure

```
amlf/            framework package (config, data, features, models, attacks, defenses, detector, framework)
app/main.py      FastAPI server
web/index.html   dashboard (served at /)
scripts/train.py training + full evaluation -> artifacts/
data/            ClaMP dataset
tests/           pytest suite (TC01-TC10, API, reproducibility) + benign PE fixtures
docs/            architecture, limitations, setup guide
render.yaml      optional Render blueprint for a hosted demo
run.py           one-command launcher
```

## Safety

Uploaded files are only parsed with `pefile`. They are never executed, modified or stored. All attacks operate on numeric feature vectors and do not create or modify executables.
