# Running the framework on a new machine

Everything below was verified from a fresh `git clone` (new virtual environment, no cached files): install, first-run training, dashboard served, `pytest` 30 passed.

## 1. Requirements

- Python **3.10 or newer** (`py -3 --version` on Windows, `python3 --version` elsewhere). Install from https://www.python.org/downloads/ if missing, and tick "Add python.exe to PATH".
- Internet for the one-time `pip install`. After that the app runs fully offline.
- About 1 GB free disk, 2 GB RAM. No GPU, no paid services.

## 2. Windows (PowerShell)

```powershell
git clone https://github.com/vivaswaan-s/adversarial-ml-framework.git
cd adversarial-ml-framework
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```

No git? Download the ZIP from the GitHub page (Code → Download ZIP), unzip, and start from the `cd` line.

If PowerShell refuses to activate the venv:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

(Or skip activation and call `.venv\Scripts\python.exe run.py` directly.)

## 3. macOS / Linux

```bash
git clone https://github.com/vivaswaan-s/adversarial-ml-framework.git
cd adversarial-ml-framework
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

## 4. What happens on first run

`run.py` trains every model (about 1 to 2 minutes), runs the full evaluation and 9 integrity checks, writes `artifacts/`, then serves **http://localhost:8000**. Later runs start in seconds. It retrains automatically if the saved models came from a different Python or scikit-learn version. Force it with `python run.py --retrain`.

`artifacts/framework.joblib` is not committed (it depends on the scikit-learn version), so every machine builds its own. Retraining rewrites `artifacts/results.json` with a different timestamp and floating-point noise at the 1e-13 level; the reported numbers are unchanged. Git will show the file as modified. That is expected.

## 5. Check that it works

With the venv active, in a second terminal:

```
pytest -v
```

Expect **30 passed**. Then in the dashboard:

| Page | What to do | Expected |
|---|---|---|
| Overview | Open it | KPIs and clean accuracy bars load |
| Scan a File | Upload `tests/fixtures/benign_cli64.exe` | Decision ALLOW, with features and scores |
| Scan a File | Upload any `.txt` file | Rejected as not a PE file (HTTP 422) |
| Attack Simulator | Run each of FGSM, PGD-40, Mimicry, GAMMA-style | Log streams live, then result cards. PGD at ε = 0.5: RF 2.9%, GB 3.3%, LR 6.6%, ADV 0.2% |
| Defense Tester | Run Adversarial Training, Ensemble, Squeezing, Layered | Log streams, then a table. Layered: 0 or 1 of 513 get through |
| Analysis | "Re-run Full Benchmark Live" (about 1 minute) | Ends with "identical to stored results" |

The **Log speed** selector in the top bar (Fast / Normal / Presentation) sets how quickly log lines are printed. The lines are real server output; the selector only changes the pace.

The two fixture `.exe` files are harmless launchers from the MIT-licensed setuptools package. Antivirus software may scan them.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found | Use `py -3` on Windows, or reinstall Python with "Add to PATH" ticked |
| `An Application Control policy has blocked this file` when importing pandas | A managed-device policy (WDAC / Smart App Control) is blocking compiled Python packages. Use a machine without that policy, or run inside WSL or a hosted deployment. Do not try to disable the policy on a managed device |
| `Address already in use` | Another program holds port 8000. Close it, or run `uvicorn app.main:app --port 8001` and open that port |
| Browser cannot reach localhost:8000 | Wait for the line `[run] Open http://localhost:8000`, and check the terminal is still running |
| `pip install` fails offline | Run the install once with internet, before the demo |
| Training says an integrity check failed | The script exits with code 1. Do not present those numbers; check the Python and package versions with `pip list` |
| Attack runs look frozen | GAMMA-style takes 4 to 20 seconds against several targets. The progress bar shows real stage completion |

## 7. Hosted copy (optional)

`render.yaml` is a Render blueprint (free plan). On render.com: New → Blueprint → select this repo. The build runs `pip install -r requirements.txt && python scripts/train.py`.

Free-tier limits to expect (see https://render.com/docs/free): the service sleeps after 15 minutes without traffic and takes about a minute to wake, and it has 512 MB RAM and 0.1 CPU, so live GAMMA-style and benchmark runs can be slow. Open the URL a few minutes before presenting.
