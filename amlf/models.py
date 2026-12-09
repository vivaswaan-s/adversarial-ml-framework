"""Base detection layer: classifiers and the attacker's substitute model.

All models consume standardised features ``z`` (see ``data.FeatureSpace``).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from . import config as C

MODEL_NAMES = {"RF": "Random Forest", "GB": "Gradient Boosting", "LR": "Logistic Regression"}


def build_rf(seed=C.SEED):
    return RandomForestClassifier(random_state=seed, **C.MODELS.rf)


def build_gb(seed=C.SEED):
    return GradientBoostingClassifier(random_state=seed, **C.MODELS.gb)


def build_lr(seed=C.SEED):
    return LogisticRegression(random_state=seed, **C.MODELS.lr)


def train_base_models(Z, y, seed=C.SEED) -> dict:
    models = {"RF": build_rf(seed), "GB": build_gb(seed), "LR": build_lr(seed)}
    for m in models.values():
        m.fit(Z, y)
    return models


def p_malware(model, Z) -> np.ndarray:
    """Probability of the malware class (column for label 1)."""
    idx = list(model.classes_).index(1)
    return model.predict_proba(np.atleast_2d(Z))[:, idx]


class Surrogate:
    """Differentiable substitute model used by gradient-based attacks.

    The attacker does not have gradients of the tree-based targets, so FGSM
    and PGD compute gradients on this network and rely on *transferability*
    (Papernot et al., 2016). Threat model: gray-box - the attacker knows the
    feature set and has comparable training data, but not the target model.
    """

    def __init__(self, seed=C.SEED, params=None):
        self.net = MLPClassifier(random_state=seed, **(params or C.MODELS.surrogate))

    def fit(self, Z, y):
        self.net.fit(Z, y)
        return self

    def proba(self, Z):
        return p_malware(self.net, Z)

    def grad_loss(self, Z, y) -> np.ndarray:
        """d BCE(f(z), y) / dz, computed by manual back-propagation through
        the ReLU network learned by scikit-learn."""
        W, b = self.net.coefs_, self.net.intercepts_
        acts, pre = [np.atleast_2d(Z)], []
        for i, (w, bi) in enumerate(zip(W, b)):
            h = acts[-1] @ w + bi
            pre.append(h)
            acts.append(np.maximum(h, 0) if i < len(W) - 1 else 1 / (1 + np.exp(-h)))
        p = acts[-1]                       # (n, 1) sigmoid output = P(malware)
        delta = p - np.asarray(y, float).reshape(-1, 1)   # dL/dlogit for BCE
        for i in range(len(W) - 1, -1, -1):
            grad_in = delta @ W[i].T
            if i > 0:
                delta = grad_in * (pre[i - 1] > 0)
        return grad_in
