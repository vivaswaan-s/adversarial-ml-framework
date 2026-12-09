"""Defense module: adversarial training, ensemble, feature squeezing.

Each defense exposes the same two calls so the evaluator can treat them
uniformly:

    score(Z)   -> P(malware) as seen by an attacker querying the system
    detects(Z) -> bool array, True if the sample is NOT allowed through
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .attacks import pgd
from .data import FeatureSpace
from .models import build_rf, p_malware


class ModelTarget:
    """Undefended classifier wrapped in the common interface."""

    def __init__(self, model):
        self.model = model

    def score(self, Z):
        return p_malware(self.model, Z)

    def detects(self, Z):
        return self.score(Z) >= 0.5


def adversarial_training(Z_train, y_train, surrogate, fs: FeatureSpace,
                         eps=C.DEFENSES.adv_train_eps, seed=C.SEED):
    """Madry-style data augmentation: add a PGD version of every training
    malware sample (labelled malware) and refit the Random Forest."""
    Z_mal = Z_train[y_train == 1]
    Z_adv = pgd(surrogate, fs, Z_mal, eps=eps, seed=seed).Z_adv
    Z_aug = np.vstack([Z_train, Z_adv])
    y_aug = np.concatenate([y_train, np.ones(len(Z_adv), dtype=int)])
    model = build_rf(seed).fit(Z_aug, y_aug)
    info = dict(clean=int(len(Z_train)), adversarial=int(len(Z_adv)), total=int(len(Z_aug)), eps=eps)
    return model, info


class EnsembleTarget:
    """Soft-voting ensemble: mean P(malware) of RF, GB and LR."""

    def __init__(self, models: dict):
        self.models = models

    def score(self, Z):
        return np.mean([p_malware(m, Z) for m in self.models.values()], axis=0)

    def detects(self, Z):
        return self.score(Z) >= 0.5


class FeatureSqueezer:
    """Feature squeezing (Xu et al., NDSS 2018) adapted to tabular features.

    squeeze(x): every continuous feature (byte sizes, entropies) is replaced by
    the median of its quantile bin (bins fitted on training data); flags and
    small integers are left unchanged. A sample is flagged as adversarial when
    |P(x) - P(squeeze(x))| > tau, with tau set so that at most
    ``squeeze_fpr`` of clean validation samples are flagged.
    """

    def __init__(self, model, fs: FeatureSpace, bins=C.DEFENSES.squeeze_bins):
        self.model, self.fs, self.bins = model, fs, bins
        kinds = np.array([f.kind for f in C.FEATURES])
        self.cont = np.isin(kinds, ["size", "ent"])
        self.edges, self.centres, self.tau = {}, {}, None

    def fit(self, X_train_raw, Z_val, fpr=C.DEFENSES.squeeze_fpr):
        for j in np.where(self.cont)[0]:
            col = X_train_raw[:, j]
            e = np.unique(np.quantile(col, np.linspace(0, 1, self.bins + 1)))
            self.edges[j] = e
            idx = np.clip(np.searchsorted(e, col, side="right") - 1, 0, len(e) - 2)
            self.centres[j] = np.array([np.median(col[idx == k]) if np.any(idx == k) else (e[k] + e[k + 1]) / 2
                                        for k in range(len(e) - 1)])
        diff = self._diff(Z_val)
        self.tau = float(np.quantile(diff, 1 - fpr))
        return self

    def squeeze(self, Z):
        X = self.fs.to_raw(Z)
        for j, e in self.edges.items():
            idx = np.clip(np.searchsorted(e, X[:, j], side="right") - 1, 0, len(e) - 2)
            X[:, j] = self.centres[j][idx]
        return self.fs.to_z(X)

    def diff(self, Z):
        return self._diff(Z)

    def _diff(self, Z):
        return np.abs(p_malware(self.model, Z) - p_malware(self.model, self.squeeze(Z)))

    def flagged(self, Z):
        return self._diff(Z) > self.tau


class SqueezeTarget:
    """Random Forest + feature-squeezing detector. A flagged sample is
    rejected, so a query that triggers the detector returns score 1.0."""

    def __init__(self, model, squeezer: FeatureSqueezer):
        self.model, self.squeezer = model, squeezer

    def score(self, Z):
        p = p_malware(self.model, Z)
        return np.where(self.squeezer.flagged(Z), 1.0, p)

    def detects(self, Z):
        return (p_malware(self.model, Z) >= 0.5) | self.squeezer.flagged(Z)
