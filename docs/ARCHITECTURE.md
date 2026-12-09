# Architecture

## 1. Layered design (report Chapter 4) and its implementation

```
              ┌──────────────────────────── Evaluation & feedback (framework.py) ─────────────────────────────┐
              │  clean metrics · attack × defense benchmark · ε-sweep · 4× stress test · integrity checks     │
              ▼                                                                                               │
 PE file ─► Representation ─► Base detection ─────────► Auxiliary detection ─────► Decision policy ─► ALLOW / DEFER / BLOCK
            features.py        hardened RF (adv. train)  Isolation Forest anomaly   P ≥ 0.50 → BLOCK
            20 header features RF · GB · LR              RF/GB/LR disagreement      0.30 ≤ P < 0.50 or any
            log + standardise                            feature-squeezing shift    signal fired → DEFER
                                                                                    otherwise → ALLOW
                        ▲
 Attacks (attacks.py) ──┘  FGSM · PGD-40 (gray-box transfer) · Mimicry · GAMMA-style (black-box)
```

## 2. Modules

| Report module (§5.1) | File | Main classes / functions |
|---|---|---|
| 5.1.1 Input collection | `features.py` | `validate_sample` (MZ header, size limit), `InvalidSampleError` |
| 5.1.2 Feature extraction | `features.py`, `data.py` | `extract_features`, `FeatureSpace` (transform, inverse, projection onto valid vectors) |
| 5.1.3 Base classification | `models.py` | `train_base_models`, `p_malware`, `Surrogate` (attacker's differentiable substitute) |
| 5.1.4 Adversarial attack analysis | `attacks.py` | `fgsm`, `pgd`, `mimicry`, `gamma`, `constraint_violations`, `perturbation_stats` |
| 5.1.5 Auxiliary detection | `detector.py` | `AuxiliaryDetector` |
| 5.1.6 Defense | `defenses.py` | `adversarial_training`, `EnsembleTarget`, `FeatureSqueezer`, `SqueezeTarget` |
| 5.1.7 Decision & evaluation | `detector.py`, `framework.py` | `DecisionPolicy`, `Framework.evaluate`, `integrity_checks` |
| Configuration | `config.py` | every hyper-parameter, feature specification and threshold |
| Interface | `app/main.py`, `web/index.html` | REST API, dashboard |

### Class diagram correspondence (report Fig. 4.6)

| Report class | Implemented as |
|---|---|
| MalwareSample | uploaded bytes + `meta` returned by `extract_features` (sha256, size, machine, sections) |
| FeatureExtractor | `features.extract_features` + `data.FeatureSpace` |
| MalwareClassifier | scikit-learn models in `Framework.models`, `Framework.adv_model` |
| AdversarialDetector | `detector.AuxiliaryDetector` |
| DecisionEngine | `detector.DecisionPolicy` |
| EvaluationModule | `framework.metrics`, `Framework.evaluate`, `Framework.integrity_checks` |

## 3. Data flow (Algorithm 1)

1. **Receive** the file (`POST /api/scan`).
2. **Validate**: non-empty, ≤ 50 MB, `MZ` header, parseable by `pefile`. Anything else returns HTTP 422.
3. **Extract** the 20 features with the ClaMP definitions.
4. **Represent**: log1p on byte sizes, then standardise with the scaler fitted on training data.
5. **Classify** with the hardened (adversarially trained) Random Forest, and also report RF, GB and LR.
6. **Auxiliary detection**: three signals, each with a threshold calibrated on *benign* validation files.
7. **Decision policy**: BLOCK / DEFER / ALLOW.
8. **Report**: decision, probabilities, signal scores against thresholds, extracted features, file metadata.

## 4. Threat model

| Attack | Knowledge | Space | Access to target | Budget |
|---|---|---|---|---|
| FGSM | Gray-box: feature set and similar data; gradients from the attacker's own substitute MLP | Feature | None (transfer) | L∞ ε = 0.3 σ, 1 step |
| PGD-40 | Same as FGSM | Feature | None (transfer) | L∞ ε = 0.5 σ, 40 steps, random start |
| Mimicry | Benign statistics only | Feature | None | 55% blend toward the benign centroid |
| GAMMA-style | Black-box: output score only | Feature, constrained to additive / free features | 720 queries per sample (2,880 in the stress test) | minimise score + λ·‖δ‖₁ |

GAMMA-style modification rules (from `config.FEATURES`):
- **Increase only** (content can be added, not removed): number of sections, standard sections, initialised data size, file size, version info.
- **Free within the valid range**: header checksum, `.data` entropy, file entropy.
- **Locked**: everything else (code size, entry point, flags, versions, subsystem, `.text` entropy).

After every step, each attack projects its vectors back to valid values (training range widened to include the sample's own values, integers rounded). FGSM and PGD then revert any feature that rounding pushed outside the ε-ball.

## 5. Evaluation protocol (following Carlini et al., 2019)

- **Attack set:** test malware detected by *every* model and defense. Evasion therefore measures the attack, not natural errors.
- **Adaptive black-box attacks:** the GAMMA-style search is re-run against each defense, using whatever score that defense exposes. Squeezing exposes 1.0 when it flags a sample, and the layered system hides any non-ALLOW outcome.
- **Independent adversarial training:** the defender generates its training examples with its *own* substitute model (different architecture and seed), so the defense is not evaluated on the exact attack it was trained on.
- **Calibration:** every threshold is set on validation data and never on the test set.
- **Stress test:** 4× query budget against the two strongest defenses.
- **Reproducibility:** fixed seed 42; `tests/test_cases.py::test_live_results_match_stored` re-runs the attacks live and checks that the numbers equal the stored ones.
