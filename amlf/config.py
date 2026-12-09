"""Central configuration for the Adversarial ML Framework.

Every tunable value used by training, attacks, defenses and the decision
policy lives here so that experiments are reproducible and documented in one
place.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "ClaMP_Integrated-5184.csv"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "framework.joblib"
RESULTS_PATH = ARTIFACT_DIR / "results.json"

SEED = 42
LABEL = "class"  # 0 = benign, 1 = malware

# ---------------------------------------------------------------------------
# Feature specification
# ---------------------------------------------------------------------------
# kind:  "bin"  -> 0/1 flag
#        "int"  -> small integer (counts, versions, enums)
#        "size" -> non-negative byte quantity (log1p-transformed before scaling)
#        "ent"  -> Shannon entropy in bits, range [0, 8]
# attack: how the constrained black-box (GAMMA-style) attack may change it
#        "lock" -> cannot change (would alter code / loader behaviour)
#        "inc"  -> may only increase (content can be added, not removed)
#        "free" -> may move in either direction within its valid range
@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    kind: str
    attack: str
    desc: str


FEATURES: list[Feature] = [
    Feature("NumberOfSections", "Number of sections", "int", "inc", "FILE_HEADER.NumberOfSections"),
    Feature("MajorLinkerVersion", "Linker major version", "int", "lock", "OPTIONAL_HEADER.MajorLinkerVersion"),
    Feature("SizeOfCode", "Size of code", "size", "lock", "OPTIONAL_HEADER.SizeOfCode (bytes)"),
    Feature("SizeOfInitializedData", "Size of initialised data", "size", "inc", "OPTIONAL_HEADER.SizeOfInitializedData (bytes)"),
    Feature("AddressOfEntryPoint", "Entry point RVA", "size", "lock", "OPTIONAL_HEADER.AddressOfEntryPoint"),
    Feature("MajorOperatingSystemVersion", "Min. OS major version", "int", "lock", "OPTIONAL_HEADER.MajorOperatingSystemVersion"),
    Feature("MajorSubsystemVersion", "Subsystem major version", "int", "lock", "OPTIONAL_HEADER.MajorSubsystemVersion"),
    Feature("CheckSum", "Header checksum", "size", "free", "OPTIONAL_HEADER.CheckSum (recomputable by the attacker)"),
    Feature("Subsystem", "Subsystem (GUI/CUI)", "int", "lock", "OPTIONAL_HEADER.Subsystem"),
    Feature("FH_char0", "Relocations stripped", "bin", "lock", "IMAGE_FILE_RELOCS_STRIPPED flag"),
    Feature("FH_char12", "Is DLL", "bin", "lock", "IMAGE_FILE_DLL flag"),
    Feature("OH_DLLchar0", "ASLR (dynamic base)", "bin", "lock", "IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE flag"),
    Feature("OH_DLLchar2", "DEP (NX compatible)", "bin", "lock", "IMAGE_DLLCHARACTERISTICS_NX_COMPAT flag"),
    Feature("sus_sections", "Non-standard sections", "int", "lock", "Sections whose name is not a standard PE section name"),
    Feature("non_sus_sections", "Standard sections", "int", "inc", "Distinct standard section names (.text .data .rdata .idata .edata .rsrc .bss .crt .tls)"),
    Feature("E_text", "Entropy of .text", "ent", "lock", "Shannon entropy of the .text section"),
    Feature("E_data", "Entropy of .data", "ent", "free", "Shannon entropy of the .data section"),
    Feature("E_file", "File entropy", "ent", "free", "Shannon entropy of the whole file"),
    Feature("filesize", "File size", "size", "inc", "File size in bytes"),
    Feature("fileinfo", "Has version info", "bin", "inc", "Version-information resource present (FileVersion, ProductVersion, ProductName, CompanyName)"),
]
FEATURE_NAMES = [f.name for f in FEATURES]
FEATURE_BY_NAME = {f.name: f for f in FEATURES}
STANDARD_SECTIONS = {".text", ".data", ".rdata", ".idata", ".edata", ".rsrc", ".bss", ".crt", ".tls"}

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Split:
    test_size: float = 0.20        # held-out test set
    val_size: float = 0.20         # validation set (threshold calibration only)


@dataclass(frozen=True)
class ModelParams:
    rf: dict = field(default_factory=lambda: dict(n_estimators=200, min_samples_leaf=1, n_jobs=-1))
    gb: dict = field(default_factory=lambda: dict(n_estimators=150, learning_rate=0.05, max_depth=3))
    lr: dict = field(default_factory=lambda: dict(C=1.0, solver="lbfgs", max_iter=2000))
    # Attacker's substitute model (gray-box): a differentiable network trained
    # on the attacker's own data, used only to compute transfer gradients.
    surrogate: dict = field(default_factory=lambda: dict(hidden_layer_sizes=(64, 32), activation="relu",
                                                        alpha=1e-3, max_iter=600, early_stopping=True))
    # Defender's own substitute, used only to generate adversarial-training
    # data. Deliberately different architecture and seed from the attacker's,
    # so adversarial training is not evaluated against the exact attack it saw.
    defender_surrogate: dict = field(default_factory=lambda: dict(hidden_layer_sizes=(32, 16), activation="relu",
                                                                 alpha=1e-3, max_iter=600, early_stopping=True))
    defender_seed: int = 7


@dataclass(frozen=True)
class AttackParams:
    fgsm_eps: float = 0.30
    pgd_eps: float = 0.50
    pgd_steps: int = 40
    pgd_step_frac: float = 0.10     # step size = frac * eps
    mimicry_alpha: float = 0.55     # blend weight toward the benign centroid
    gamma_pop: int = 24
    gamma_gens: int = 30
    gamma_lambda: float = 0.01      # penalty on modification size (z-space L1 / d)
    gamma_mut_sigma: float = 0.15
    eps_sweep: tuple = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


@dataclass(frozen=True)
class DefenseParams:
    adv_train_eps: float = 0.50     # PGD budget used to build adversarial training data
    squeeze_bins: int = 8           # quantile bins for continuous features
    squeeze_fpr: float = 0.05       # tau chosen so <=5% of clean validation samples are flagged


@dataclass(frozen=True)
class PolicyParams:
    block_threshold: float = 0.50   # P(malware) >= this -> BLOCK
    defer_low: float = 0.30         # P(malware) in [defer_low, block) -> DEFER (uncertain)
    iforest_fpr: float = 0.03       # anomaly threshold calibrated on clean validation data
    disagreement_fpr: float = 0.03  # model-disagreement threshold calibrated on validation data


SPLIT = Split()
MODELS = ModelParams()
ATTACKS = AttackParams()
DEFENSES = DefenseParams()
POLICY = PolicyParams()
