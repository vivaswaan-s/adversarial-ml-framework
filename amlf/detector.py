"""Auxiliary detection layer and decision policy (report Chapter 4).

AuxiliaryDetector combines three independent suspicion signals:
  * anomaly      - Isolation Forest score: unusual feature combinations
  * disagreement - spread of P(malware) across RF / GB / LR: representation
                   disagreement between differently-biased models
  * squeeze      - feature-squeezing prediction shift (defenses.FeatureSqueezer)
Each threshold is calibrated on clean validation data to a fixed false-alarm
rate (config.POLICY).

DecisionPolicy turns the hardened base classifier's score plus the auxiliary
signals into ALLOW / BLOCK / DEFER (Algorithm 1, steps 10-14).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from . import config as C
from .models import p_malware

ALLOW, BLOCK, DEFER = "ALLOW", "BLOCK", "DEFER"


class AuxiliaryDetector:
    def __init__(self, base_models: dict, squeezer, seed=C.SEED):
        self.base_models = base_models
        self.squeezer = squeezer
        self.iforest = IsolationForest(n_estimators=200, random_state=seed)
        self.t_anomaly = self.t_disagree = None

    def fit(self, Z_train, Z_val):
        self.iforest.fit(Z_train)
        self.t_anomaly = float(np.quantile(self._anomaly(Z_val), 1 - C.POLICY.iforest_fpr))
        self.t_disagree = float(np.quantile(self._disagreement(Z_val), 1 - C.POLICY.disagreement_fpr))
        return self

    def _anomaly(self, Z):
        return -self.iforest.score_samples(Z)        # higher = more anomalous

    def _disagreement(self, Z):
        return np.std([p_malware(m, Z) for m in self.base_models.values()], axis=0)

    def signals(self, Z) -> dict:
        a, d, q = self._anomaly(Z), self._disagreement(Z), self.squeezer.diff(Z)
        return dict(anomaly=a > self.t_anomaly, disagreement=d > self.t_disagree,
                    squeeze=q > self.squeezer.tau, anomaly_score=a, disagreement_score=d, squeeze_score=q)

    def flagged(self, Z):
        s = self.signals(Z)
        return s["anomaly"] | s["disagreement"] | s["squeeze"]


class DecisionPolicy:
    """BLOCK if the hardened classifier says malware; DEFER if the score is in
    the uncertain band or any auxiliary signal fires; otherwise ALLOW."""

    def __init__(self, hardened_model, aux: AuxiliaryDetector):
        self.model, self.aux = hardened_model, aux

    def decide(self, Z):
        p = p_malware(self.model, Z)
        flag = self.aux.flagged(Z)
        out = np.where(p >= C.POLICY.block_threshold, BLOCK,
                       np.where(flag | (p >= C.POLICY.defer_low), DEFER, ALLOW))
        return out, p, flag

    # common target interface: the attacker succeeds only on ALLOW
    def score(self, Z):
        p = p_malware(self.model, Z)
        uncertain = (p >= C.POLICY.defer_low) | self.aux.flagged(Z)
        return np.where(uncertain & (p < C.POLICY.block_threshold), np.maximum(p, 0.5), p)

    def detects(self, Z):
        return self.decide(Z)[0] != ALLOW
