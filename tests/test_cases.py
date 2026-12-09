"""Test cases TC01-TC10 from Table 6.1 of the project report, implemented
against the working system. Run:  pytest -v
"""
import numpy as np
import pytest

from amlf import attacks as A
from amlf import config as C
from amlf.detector import ALLOW, BLOCK, DEFER, DecisionPolicy
from amlf.features import InvalidSampleError, extract_features
from amlf.models import p_malware


# TC01 - Valid file input -> file accepted ----------------------------------
@pytest.mark.parametrize("name", ["benign_cli64.exe", "benign_gui32.exe"])
def test_tc01_valid_pe_accepted(name):
    from tests.conftest import FIXTURES
    out = extract_features((FIXTURES / name).read_bytes())
    assert set(out["features"]) == set(C.FEATURE_NAMES)
    assert len(out["meta"]["sha256"]) == 64


# TC02 - Invalid file input -> invalid file notification --------------------
@pytest.mark.parametrize("data", [b"", b"hello, this is a text file", b"MZ" + b"\x00" * 64, b"PK\x03\x04zipfile"])
def test_tc02_invalid_input_rejected(data):
    with pytest.raises(InvalidSampleError):
        extract_features(data)


# TC03 - Benign classification ----------------------------------------------
def test_tc03_benign_classified_benign(fw, results, benign_exe):
    for k in ["RF", "GB", "ADV", "ENS"]:
        assert 1 - results["clean"][k]["fpr"] >= 0.95, f"{k} specificity below 95%"
    scan = fw.scan(extract_features(benign_exe)["features"])
    assert scan["decision"] != BLOCK


# TC04 - Malware classification ---------------------------------------------
def test_tc04_malware_classified_malicious(results):
    for k in ["RF", "GB", "ADV", "ENS"]:
        assert results["clean"][k]["recall"] >= 0.95, f"{k} recall below 95%"
    assert results["clean"]["LAYERED"]["malware_allowed"] <= 0.02


# TC05 - Feature extraction -> required features extracted -----------------
def test_tc05_feature_extraction_correct(benign_exe):
    f1 = extract_features(benign_exe)["features"]
    f2 = extract_features(benign_exe)["features"]
    assert f1 == f2, "extraction must be deterministic"
    for spec in C.FEATURES:
        v = f1[spec.name]
        if spec.kind == "bin":
            assert v in (0, 1)
        elif spec.kind == "ent":
            assert 0.0 <= v <= 8.0
        else:
            assert v >= 0 and float(v).is_integer()
    assert f1["filesize"] == len(benign_exe)
    assert f1["sus_sections"] + f1["non_sus_sections"] == f1["NumberOfSections"]


# TC06 - Suspicious input detection -> auxiliary detector flags sample -----
def test_tc06_auxiliary_detector_flags_suspicious(fw, attack_set):
    """The auxiliary layer must catch adversarial samples that already got
    past a classifier far more often than it raises false alarms on clean
    benign files."""
    Zv_benign = fw.fs.to_z(fw.X_val[fw.y_val == 0])
    clean_rate = fw.aux.flagged(Zv_benign).mean()
    assert clean_rate <= 0.15
    outlier = fw.fs.to_z(fw.fs.hi[None, :])          # every feature at its extreme
    assert fw.aux.flagged(outlier)[0]
    rf = fw.targets()["RF"]
    mim = A.mimicry(fw.fs, attack_set, fw.benign_centroid).Z_adv
    evading = mim[~rf.detects(mim)]
    assert len(evading) > 0
    assert fw.aux.flagged(evading).mean() > 3 * clean_rate


# TC07 - Adversarial sample analysis ---------------------------------------
def test_tc07_attacks_respect_threat_model(fw, attack_set):
    Z0 = attack_set
    for res, eps in [(A.fgsm(fw.surrogate, fw.fs, Z0, 0.3), 0.3), (A.pgd(fw.surrogate, fw.fs, Z0, 0.5), 0.5)]:
        assert np.abs(res.Z_adv - Z0).max() <= eps + 1e-6
    g = A.gamma(fw.targets()["RF"].score, fw.fs, Z0[:60], pop=12, gens=8)
    v = A.constraint_violations(Z0[:60], g.Z_adv)
    assert v == {"locked_changed": 0, "decreased_inc": 0}
    assert g.queries_per_sample == 96
    # the black-box search must actually lower the target's score
    assert p_malware(fw.models["RF"], g.Z_adv).mean() < p_malware(fw.models["RF"], Z0[:60]).mean()


# TC08 - Decision policy -> uncertain sample deferred -----------------------
class _Model:
    classes_ = np.array([0, 1])

    def __init__(self, p):
        self.p = np.asarray(p, float)

    def predict_proba(self, Z):
        return np.c_[1 - self.p, self.p]


class _Aux:
    def __init__(self, flags):
        self.flags = np.asarray(flags, bool)

    def flagged(self, Z):
        return self.flags


def test_tc08_decision_policy():
    Z = np.zeros((5, len(C.FEATURES)))
    p = [0.05, 0.40, 0.05, 0.70, 0.70]
    flags = [False, False, True, False, True]
    decisions, _, _ = DecisionPolicy(_Model(p), _Aux(flags)).decide(Z)
    assert list(decisions) == [ALLOW, DEFER, DEFER, BLOCK, BLOCK]


# TC09 - Validity verification of modified samples --------------------------
def test_tc09_modified_samples_are_valid_feature_vectors(fw, attack_set):
    """Feature-space validity: every adversarial vector is inside the valid
    range and integral where required. (Executing modified binaries is out of
    scope: no binary is produced - see docs/LIMITATIONS.)"""
    Z0 = attack_set
    ref = fw.fs.to_raw(Z0)
    for key in ["FGSM", "PGD", "Mimicry"]:
        Zadv = fw.run_attack(key, Z0).Z_adv
        assert fw.fs.check_valid_raw(fw.fs.to_raw(Zadv), ref).all(), key


# TC10 - Performance evaluation -> metrics generated ------------------------
def test_tc10_metrics_generated(results):
    n_test = results["dataset"]["test"]["total"]
    for k in ["RF", "GB", "LR", "ADV", "ENS", "SQ"]:
        m = results["clean"][k]
        assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == n_test
        for key in ["accuracy", "precision", "recall", "f1", "fpr", "fnr"]:
            assert 0.0 <= m[key] <= 1.0
    for a in results["attacks"].values():
        assert set(a["evaded"]) == {"RF", "GB", "LR", "ADV", "ENS", "SQ", "LAYERED"}
    failed = [c[0] for c in results["checks"] if not c[1]]
    assert not failed, f"integrity checks failed: {failed}"


# Reproducibility: live evaluation equals the stored results ----------------
@pytest.mark.parametrize("key", ["FGSM", "PGD", "Mimicry"])
def test_live_results_match_stored(fw, results, attack_set, key):
    live = fw.evaluate_attack(key, Z0=attack_set)
    assert live["evaded"] == results["attacks"][key]["evaded"]
