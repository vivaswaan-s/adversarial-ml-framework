"""Framework: builds, stores and evaluates the complete attack-defend system.

    Representation -> Base detection -> Auxiliary detection -> Decision policy
                         ^                                         |
                         +------ Evaluation & feedback <-----------+

``Framework.build()`` trains everything from the dataset; ``Framework.load()``
restores a trained framework from ``artifacts/framework.joblib``.
"""
from __future__ import annotations

import platform
import time

import joblib
import numpy as np
import sklearn
from sklearn.metrics import confusion_matrix, roc_auc_score

from . import attacks as A
from . import config as C
from .data import FeatureSpace, load_dataset, split_dataset
from .defenses import (EnsembleTarget, FeatureSqueezer, ModelTarget, SqueezeTarget,
                       adversarial_training)
from .detector import ALLOW, BLOCK, DEFER, AuxiliaryDetector, DecisionPolicy
from .features import to_vector
from .models import MODEL_NAMES, Surrogate, p_malware, train_base_models

ATTACK_KEYS = ["FGSM", "PGD", "Mimicry", "GAMMA"]
MODEL_KEYS = ["RF", "GB", "LR"]
DEFENSE_KEYS = ["ADV", "ENS", "SQ", "LAYERED"]
DEFENSE_NAMES = {
    "ADV": "Adversarial training (PGD-augmented RF)",
    "ENS": "Ensemble (RF + GB + LR, soft vote)",
    "SQ": "Feature squeezing (RF + squeeze detector)",
    "LAYERED": "Layered system (hardened RF + auxiliary detector + policy)",
}
ATTACK_META = {
    "FGSM": dict(label="FGSM", access="Gray-box (transfer)", space="Feature", refs="[1] [8]"),
    "PGD": dict(label="PGD-40", access="Gray-box (transfer)", space="Feature", refs="[2] [8]"),
    "Mimicry": dict(label="Mimicry", access="Black-box (0 queries)", space="Feature", refs="[3] [4]"),
    "GAMMA": dict(label="GAMMA-style", access="Black-box (queries)", space="Feature (constrained)", refs="[5] [6]"),
}


def lib_versions() -> dict:
    """Pickled models are only safe to load with the library versions they
    were trained with; run.py retrains automatically when these differ."""
    return {"python": platform.python_version().rsplit(".", 1)[0], "sklearn": sklearn.__version__,
            "numpy": np.__version__}


def metrics(y, p, thr=0.5) -> dict:
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    tn, fp, fn, tp = map(int, (tn, fp, fn, tp))
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=acc, precision=prec, recall=rec, f1=f1,
                fpr=fp / (fp + tn) if fp + tn else 0.0, fnr=fn / (fn + tp) if fn + tp else 0.0,
                roc_auc=float(roc_auc_score(y, p)))


class Framework:
    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, seed=C.SEED, log=print) -> "Framework":
        self = cls()
        self.seed = seed
        self.lib_versions = lib_versions()
        df, info = load_dataset()
        s = split_dataset(df, info, seed)
        self.split_info = s.info
        self.X_train, self.y_train = s.X_train, s.y_train
        self.X_test, self.y_test = s.X_test, s.y_test
        self.X_val, self.y_val = s.X_val, s.y_val

        self.fs = FeatureSpace().fit(s.X_train)
        Zt, Zv = self.fs.to_z(s.X_train), self.fs.to_z(s.X_val)
        self.timings = {}

        t = time.perf_counter()
        self.models = train_base_models(Zt, s.y_train, seed)
        self.timings["base_models_s"] = time.perf_counter() - t
        log(f"[train] RF/GB/LR trained in {self.timings['base_models_s']:.1f}s")

        t = time.perf_counter()
        self.surrogate = Surrogate(seed).fit(Zt, s.y_train)
        self.timings["surrogate_s"] = time.perf_counter() - t

        t = time.perf_counter()
        self.defender_surrogate = Surrogate(C.MODELS.defender_seed, C.MODELS.defender_surrogate).fit(Zt, s.y_train)
        self.adv_model, self.adv_info = adversarial_training(Zt, s.y_train, self.defender_surrogate, self.fs, seed=seed)
        self.timings["adversarial_training_s"] = time.perf_counter() - t
        log(f"[train] adversarially trained RF in {self.timings['adversarial_training_s']:.1f}s")

        # thresholds are false-alarm rates, so they are calibrated on clean
        # *benign* validation samples only
        Zv_benign = Zv[s.y_val == 0]
        self.squeezer = FeatureSqueezer(self.models["RF"], self.fs).fit(s.X_train, Zv_benign)
        self.aux = AuxiliaryDetector(self.models, self.squeezer, seed).fit(Zt, Zv_benign)
        self.policy = DecisionPolicy(self.adv_model, self.aux)
        self.benign_centroid = Zt[s.y_train == 0].mean(axis=0)
        log("[train] squeezer, auxiliary detector and decision policy calibrated")
        return self

    def save(self, path=C.MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path=C.MODEL_PATH) -> "Framework":
        return joblib.load(path)

    # ---------------------------------------------------------------- targets
    def targets(self) -> dict:
        return {
            "RF": ModelTarget(self.models["RF"]),
            "GB": ModelTarget(self.models["GB"]),
            "LR": ModelTarget(self.models["LR"]),
            "ADV": ModelTarget(self.adv_model),
            "ENS": EnsembleTarget(self.models),
            "SQ": SqueezeTarget(self.models["RF"], self.squeezer),
            "LAYERED": self.policy,
        }

    def attack_set(self):
        """Test malware detected by *every* target, so that measured evasion is
        caused by the attack and not by a model's natural errors."""
        Z = self.fs.to_z(self.X_test[self.y_test == 1])
        ok = np.ones(len(Z), bool)
        for t in self.targets().values():
            ok &= t.detects(Z)
        return Z[ok], int((self.y_test == 1).sum())

    # ---------------------------------------------------------------- attacks
    def run_attack(self, key, Z0, target_key="RF", eps=None):
        if key == "FGSM":
            return A.fgsm(self.surrogate, self.fs, Z0, eps if eps is not None else C.ATTACKS.fgsm_eps)
        if key == "PGD":
            return A.pgd(self.surrogate, self.fs, Z0, eps if eps is not None else C.ATTACKS.pgd_eps, seed=self.seed)
        if key == "Mimicry":
            return A.mimicry(self.fs, Z0, self.benign_centroid)
        if key == "GAMMA":
            return A.gamma(self.targets()[target_key].score, self.fs, Z0, seed=self.seed)
        raise KeyError(key)

    def evaluate_attack(self, key, eps=None, Z0=None, log=None, targets=None) -> dict:
        """Run one attack against every undefended model and every defense.
        Transfer and mimicry examples are target-independent and generated once;
        the query-based GAMMA-style search is re-run against each target
        (adaptive to whatever the target outputs)."""
        if Z0 is None:
            Z0 = self.attack_set()[0]
        T = self.targets()
        keys = targets or (MODEL_KEYS + DEFENSE_KEYS)
        out = dict(key=key, n=int(len(Z0)), evaded={}, seconds={}, queries=0)
        if key == "GAMMA":
            per_target = {}
            for tk in keys:
                r = self.run_attack(key, Z0, tk)
                per_target[tk] = r
                out["evaded"][tk] = int((~T[tk].detects(r.Z_adv)).sum())
                out["seconds"][tk] = round(r.seconds, 2)
                if log:
                    log(f"GAMMA-style vs {tk}: {out['evaded'][tk]}/{len(Z0)} evaded "
                        f"({r.queries_per_sample} queries/sample, {r.seconds:.1f}s)")
            main = per_target.get("RF") or next(iter(per_target.values()))
            out["queries"] = main.queries_per_sample
            out["curve"] = {tk: per_target[tk].curve for tk in ("RF", "ADV") if tk in per_target}
            out["violations"] = {tk: A.constraint_violations(Z0, r.Z_adv) for tk, r in per_target.items()}
            out["valid"] = all(self.fs.check_valid_raw(self.fs.to_raw(r.Z_adv), self.fs.to_raw(Z0)).all()
                               for r in per_target.values())
        else:
            main = self.run_attack(key, Z0, eps=eps)
            for tk in keys:
                out["evaded"][tk] = int((~T[tk].detects(main.Z_adv)).sum())
            out["seconds"]["generation"] = round(main.seconds, 3)
            out["valid"] = bool(self.fs.check_valid_raw(self.fs.to_raw(main.Z_adv), self.fs.to_raw(Z0)).all())
            if log:
                log(f"{key}: generated {len(Z0)} adversarial vectors in {main.seconds:.2f}s")
        out["params"] = main.params
        out["perturbation"] = A.perturbation_stats(Z0, main.Z_adv)
        out["sample_delta"] = {n: round(float(v), 3) for n, v in zip(C.FEATURE_NAMES, main.Z_adv[0] - Z0[0])}
        raw0, raw1 = self.fs.to_raw(Z0[0])[0], self.fs.to_raw(main.Z_adv[0])[0]
        out["sample_raw"] = {n: [round(float(a), 3), round(float(b), 3)]
                             for n, a, b in zip(C.FEATURE_NAMES, raw0, raw1)}
        if key != "GAMMA":
            out["layered_decisions"] = self._decision_counts(main.Z_adv)
        elif "LAYERED" in per_target:
            out["layered_decisions"] = self._decision_counts(per_target["LAYERED"].Z_adv)
        return out

    def _decision_counts(self, Z):
        d, _, _ = self.policy.decide(Z)
        return {k: int((d == k).sum()) for k in (ALLOW, DEFER, BLOCK)}

    def eps_sweep(self, Z0):
        T = self.targets()
        res = {tk: [] for tk in ["RF", "GB", "LR", "ADV"]}
        for e in C.ATTACKS.eps_sweep:
            Za = A.pgd(self.surrogate, self.fs, Z0, eps=e, seed=self.seed).Z_adv
            for tk in res:
                res[tk].append(int((~T[tk].detects(Za)).sum()))
        return dict(eps=list(C.ATTACKS.eps_sweep), evaded=res)

    def stress_test(self, Z0, pop=48, gens=60):
        """Re-run the GAMMA-style search with 4x the query budget against the
        two strongest defenses, to check that low evasion is not just a
        consequence of a weak attack."""
        T = self.targets()
        out = dict(queries=pop * gens, evaded={}, decisions={})
        for tk in ["ADV", "LAYERED"]:
            r = A.gamma(T[tk].score, self.fs, Z0, pop=pop, gens=gens, seed=self.seed + 1)
            out["evaded"][tk] = int((~T[tk].detects(r.Z_adv)).sum())
            out["decisions"][tk] = self._decision_counts(r.Z_adv)
        return out

    # ------------------------------------------------------------ inference
    def scan(self, features: dict) -> dict:
        """Full Algorithm 1 on one extracted feature vector."""
        x = to_vector(features)
        z = self.fs.to_z(x)
        decision, p_hard, flag = self.policy.decide(z)
        sig = self.aux.signals(z)
        in_range = bool(((x >= self.fs.lo) & (x <= self.fs.hi)).all())
        out_of_range = [n for n, v, lo, hi in zip(C.FEATURE_NAMES, x[0], self.fs.lo, self.fs.hi) if v < lo or v > hi]
        return dict(
            decision=str(decision[0]),
            p_malware={"ADV": float(p_hard[0]), **{k: float(p_malware(m, z)[0]) for k, m in self.models.items()}},
            auxiliary=dict(flagged=bool(flag[0]), anomaly=bool(sig["anomaly"][0]),
                           disagreement=bool(sig["disagreement"][0]), squeeze=bool(sig["squeeze"][0]),
                           anomaly_score=float(sig["anomaly_score"][0]), anomaly_threshold=self.aux.t_anomaly,
                           disagreement_score=float(sig["disagreement_score"][0]),
                           disagreement_threshold=self.aux.t_disagree,
                           squeeze_score=float(sig["squeeze_score"][0]), squeeze_threshold=self.squeezer.tau),
            within_training_range=in_range, out_of_range_features=out_of_range,
        )

    # ------------------------------------------------------------ evaluation
    def evaluate(self, log=print) -> dict:
        t_all = time.perf_counter()
        Zs = self.fs.to_z(self.X_test)
        T = self.targets()

        clean = {}
        for k in MODEL_KEYS:
            clean[k] = metrics(self.y_test, p_malware(self.models[k], Zs))
        clean["ADV"] = metrics(self.y_test, p_malware(self.adv_model, Zs))
        clean["ENS"] = metrics(self.y_test, T["ENS"].score(Zs))
        sq_det = T["SQ"].detects(Zs).astype(float)
        clean["SQ"] = metrics(self.y_test, sq_det) | {"roc_auc": None}

        # defender cost: inference latency per sample
        latency = {}
        for k in ["RF", "GB", "LR", "ADV", "ENS", "SQ", "LAYERED"]:
            t = time.perf_counter()
            T[k].detects(Zs)
            latency[k] = 1000 * (time.perf_counter() - t) / len(Zs)

        d, _, _ = self.policy.decide(Zs)
        layered_clean = {lab: {k: int(((d == k) & (self.y_test == y)).sum()) for k in (ALLOW, DEFER, BLOCK)}
                         for lab, y in (("benign", 0), ("malware", 1))}
        clean["LAYERED"] = dict(decisions=layered_clean,
                                benign_allowed=layered_clean["benign"][ALLOW] / max(1, (self.y_test == 0).sum()),
                                malware_blocked=layered_clean["malware"][BLOCK] / max(1, (self.y_test == 1).sum()),
                                malware_allowed=layered_clean["malware"][ALLOW] / max(1, (self.y_test == 1).sum()))

        Z0, n_test_mal = self.attack_set()
        log(f"[eval] attack set: {len(Z0)} of {n_test_mal} test malware detected by every target")
        attacks = {}
        for k in ATTACK_KEYS:
            attacks[k] = self.evaluate_attack(k, Z0=Z0, log=lambda m: log("[eval] " + m))
        sweep = self.eps_sweep(Z0)
        log("[eval] epsilon sweep done")
        stress = self.stress_test(Z0)
        log(f"[eval] stress test (4x query budget): layered {stress['evaded']['LAYERED']}/{len(Z0)}, "
            f"ADV {stress['evaded']['ADV']}/{len(Z0)}")

        X_tr = self.X_train
        feats = []
        imp = self.models["RF"].feature_importances_
        for j, f in enumerate(C.FEATURES):
            # flags: share of files with the flag set; everything else: median
            # (byte sizes are heavy-tailed, so means are dominated by outliers)
            stat = np.mean if f.kind == "bin" else np.median
            feats.append(dict(name=f.name, label=f.label, kind=f.kind, attack=f.attack, desc=f.desc,
                              stat="rate" if f.kind == "bin" else "median",
                              benign=float(stat(X_tr[self.y_train == 0, j])),
                              malware=float(stat(X_tr[self.y_train == 1, j])),
                              imp=float(100 * imp[j])))

        results = dict(
            meta=dict(dataset="ClaMP (Kumar et al.) - Integrated feature set", seed=self.seed,
                      env=f"Python {platform.python_version()} · scikit-learn {sklearn.__version__} · numpy {np.__version__}",
                      generated=time.strftime("%Y-%m-%d %H:%M:%S"),
                      eval_seconds=None),
            dataset=self.split_info | dict(num_features=len(C.FEATURES), attack_set=int(len(Z0)),
                                           test_malware=n_test_mal),
            models={k: dict(name=v, params=self._params(k)) for k, v in MODEL_NAMES.items()}
            | {"SURROGATE": dict(name="Surrogate MLP (attacker)", params=str(C.MODELS.surrogate))},
            defenses={k: dict(name=v) for k, v in DEFENSE_NAMES.items()},
            adv_training=self.adv_info,
            thresholds=dict(squeeze_tau=self.squeezer.tau, anomaly=self.aux.t_anomaly,
                            disagreement=self.aux.t_disagree, block=C.POLICY.block_threshold,
                            defer_low=C.POLICY.defer_low),
            clean=clean, latency_ms=latency, timings=self.timings,
            surrogate_accuracy=float(((self.surrogate.proba(Zs) >= .5) == self.y_test).mean()),
            features=feats,
            attack_meta=ATTACK_META,
            attacks=attacks, sweep=sweep, stress=stress,
        )
        results["checks"] = self.integrity_checks(results)
        results["meta"]["eval_seconds"] = round(time.perf_counter() - t_all, 1)
        return results

    def _params(self, k):
        p = {"RF": C.MODELS.rf, "GB": C.MODELS.gb, "LR": C.MODELS.lr}[k]
        return ", ".join(f"{a}={b}" for a, b in p.items() if a != "n_jobs")

    def integrity_checks(self, r) -> list:
        ds = r["dataset"]
        N = ds["attack_set"]
        tr = {tuple(x) for x in self.X_train}
        overlap = sum(tuple(x) in tr for x in self.X_test)
        cm_ok = all(r["clean"][k]["tn"] + r["clean"][k]["fp"] + r["clean"][k]["fn"] + r["clean"][k]["tp"]
                    == ds["test"]["total"] for k in ["RF", "GB", "LR", "ADV", "ENS", "SQ"])
        counts = [v for a in r["attacks"].values() for v in a["evaded"].values()]
        g = r["attacks"]["GAMMA"]["violations"]
        eps_ok = (r["attacks"]["FGSM"]["perturbation"]["max_linf"] <= C.ATTACKS.fgsm_eps + 1e-6 and
                  r["attacks"]["PGD"]["perturbation"]["max_linf"] <= C.ATTACKS.pgd_eps + 1e-6)
        imp = sum(f["imp"] for f in r["features"])
        return [
            ["Train + val + test = dataset rows", ds["train"]["total"] + ds["val"]["total"] + ds["test"]["total"] == ds["rows"],
             f"{ds['train']['total']} + {ds['val']['total']} + {ds['test']['total']} = {ds['rows']}"],
            ["No identical sample in both train and test", overlap == 0, f"{overlap} overlapping rows"],
            ["Every confusion matrix covers the full test set", cm_ok, f"test = {ds['test']['total']}"],
            ["Attack set = test malware detected by every target", 0 < N <= ds["test_malware"],
             f"{N} of {ds['test_malware']} test malware"],
            ["Every evasion count is an integer in 0..attack set", all(0 <= c <= N for c in counts), f"{len(counts)} counts"],
            ["FGSM / PGD stay within their L-inf budget (all samples)", eps_ok,
             f"max |δ| FGSM {r['attacks']['FGSM']['perturbation']['max_linf']:.3f} ≤ {C.ATTACKS.fgsm_eps}, "
             f"PGD {r['attacks']['PGD']['perturbation']['max_linf']:.3f} ≤ {C.ATTACKS.pgd_eps}"],
            ["GAMMA-style never edits locked features or decreases additive ones",
             all(v["locked_changed"] == 0 and v["decreased_inc"] == 0 for v in g.values()),
             f"checked against {len(g)} targets, all samples"],
            ["All adversarial vectors are valid (in range, integral)", all(a["valid"] for a in r["attacks"].values()),
             "range from training data; flags/counts/sizes integral"],
            ["Feature importances sum to 100%", abs(imp - 100) < 0.5, f"{imp:.1f}%"],
        ]
