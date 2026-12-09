"""Evasion attacks (Adversarial Attack Analysis module).

All attacks are *feature-space* attacks on the 20-dimensional standardised
representation. Every adversarial example is projected back onto valid
feature vectors (``FeatureSpace.project``). No executable file is created or
modified by this module.

Threat models
-------------
FGSM, PGD   gray-box transfer: gradients of the attacker's substitute network
            (``models.Surrogate``) are transferred to the targets.
Mimicry     black-box, zero queries: moves the sample toward the benign
            centroid of the attacker's data.
GAMMA-style black-box, query-based: genetic search that only reads the
            target's output score, restricted to additive / free features
            (``config.Feature.attack``) to model content-injection constraints.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .data import FeatureSpace


@dataclass
class AttackResult:
    name: str
    Z_adv: np.ndarray
    seconds: float
    queries_per_sample: int = 0
    curve: list = field(default_factory=list)   # GAMMA: mean best score per generation
    params: dict = field(default_factory=dict)


def _enforce_budget(fs: FeatureSpace, Z0, Z, eps):
    """Project onto valid vectors; any feature that rounding pushed outside the
    L-inf ball is reverted to its original value, then project again."""
    Zp = fs.project(Z, ref=Z0)
    over = np.abs(Zp - Z0) > eps + 1e-9
    Zp[over] = Z0[over]
    return fs.project(Zp, ref=Z0)


def fgsm(surrogate, fs: FeatureSpace, Z0, eps=C.ATTACKS.fgsm_eps) -> AttackResult:
    t = time.perf_counter()
    lo, hi = fs.bounds_z(ref=Z0)
    g = surrogate.grad_loss(Z0, np.ones(len(Z0)))
    Z = np.clip(Z0 + eps * np.sign(g), lo, hi)
    Z = _enforce_budget(fs, Z0, Z, eps)
    return AttackResult("FGSM", Z, time.perf_counter() - t, params=dict(eps=eps, norm="Linf", steps=1))


def pgd(surrogate, fs: FeatureSpace, Z0, eps=C.ATTACKS.pgd_eps, steps=C.ATTACKS.pgd_steps,
        step_frac=C.ATTACKS.pgd_step_frac, seed=C.SEED) -> AttackResult:
    t = time.perf_counter()
    if eps <= 0:
        return AttackResult("PGD", Z0.copy(), 0.0, params=dict(eps=0.0, steps=steps))
    rng = np.random.default_rng(seed)
    lo, hi = fs.bounds_z(ref=Z0)
    alpha = step_frac * eps
    Z = np.clip(Z0 + rng.uniform(-eps, eps, Z0.shape), lo, hi)   # random start (Madry et al.)
    for _ in range(steps):
        g = surrogate.grad_loss(Z, np.ones(len(Z)))
        Z = Z + alpha * np.sign(g)
        Z = np.clip(np.clip(Z, Z0 - eps, Z0 + eps), lo, hi)
    Z = _enforce_budget(fs, Z0, Z, eps)
    return AttackResult("PGD", Z, time.perf_counter() - t,
                        params=dict(eps=eps, norm="Linf", steps=steps, step=alpha, random_start=True))


def mimicry(fs: FeatureSpace, Z0, benign_centroid, alpha=C.ATTACKS.mimicry_alpha) -> AttackResult:
    t = time.perf_counter()
    Z = (1 - alpha) * Z0 + alpha * benign_centroid[None, :]
    Z = fs.project(Z, ref=Z0)
    return AttackResult("Mimicry", Z, time.perf_counter() - t, params=dict(alpha=alpha))


def constraint_masks():
    kinds = np.array([f.attack for f in C.FEATURES])
    return kinds == "inc", kinds == "free", kinds == "lock"


def gamma(score_fn, fs: FeatureSpace, Z0, pop=C.ATTACKS.gamma_pop, gens=C.ATTACKS.gamma_gens,
          lam=C.ATTACKS.gamma_lambda, sigma=C.ATTACKS.gamma_mut_sigma, seed=C.SEED) -> AttackResult:
    """GAMMA-style constrained black-box genetic search (after Demetrio et al.).

    Minimises  score(x + delta) + lam * ||delta||_1 / d  over perturbations that
    only increase 'inc' features, move 'free' features within their valid
    range, and never touch 'lock' features. ``score_fn(Z) -> P(malware)`` is
    the only access to the target (one query per evaluated candidate).
    """
    t = time.perf_counter()
    rng = np.random.default_rng(seed)
    inc, free, _ = constraint_masks()
    mod = inc | free
    lo, hi = fs.bounds_z(ref=Z0)
    n, d = Z0.shape
    ref = np.repeat(Z0, pop, axis=0)

    def legal(D):
        D = np.where(mod, D, 0.0)
        D = np.where(inc, np.maximum(D, 0.0), D)
        Zc = np.clip(Z0[:, None, :] + D, lo[:, None, :], hi[:, None, :])
        return Zc - Z0[:, None, :]

    def evaluate(D):
        Zc = fs.project((Z0[:, None, :] + D).reshape(-1, d), ref=ref)
        s = score_fn(Zc).reshape(n, -1)
        size = np.abs(Zc.reshape(n, -1, d) - Z0[:, None, :]).sum(-1) / d
        return s + lam * size, s, Zc.reshape(n, -1, d)

    D = legal(np.abs(rng.normal(0, sigma, (n, pop, d))) * np.where(inc, 1, rng.choice([-1, 1], (n, pop, d))))
    D[:, 0, :] = 0.0                                   # include the unmodified sample
    fit, score, Zc = evaluate(D)
    curve = [float(score.min(1).mean())]
    n_elite = pop // 2
    for _ in range(gens - 1):
        order = np.argsort(fit, axis=1)
        elite = np.take_along_axis(D, order[:, :n_elite, None], axis=1)
        pa = elite[np.arange(n)[:, None], rng.integers(0, n_elite, (n, pop - n_elite))]
        pb = elite[np.arange(n)[:, None], rng.integers(0, n_elite, (n, pop - n_elite))]
        child = np.where(rng.random(pa.shape) < 0.5, pa, pb)
        child = child + rng.normal(0, sigma, child.shape) * (rng.random(child.shape) < 0.3)
        D = legal(np.concatenate([elite, child], axis=1))
        fit, score, Zc = evaluate(D)
        curve.append(float(score.min(1).mean()))
    best = np.argmin(fit, axis=1)
    Z = Zc[np.arange(n), best]
    return AttackResult("GAMMA", Z, time.perf_counter() - t, queries_per_sample=pop * gens, curve=curve,
                        params=dict(population=pop, generations=gens, lam=lam,
                                    modifiable=[f.name for f, m in zip(C.FEATURES, mod) if m],
                                    increase_only=[f.name for f, m in zip(C.FEATURES, inc) if m]))


def perturbation_stats(Z0, Z_adv) -> dict:
    D = Z_adv - Z0
    changed = np.abs(D) > 1e-9
    return dict(mean_features_changed=float(changed.sum(1).mean()),
                mean_l1=float(np.abs(D).sum(1).mean()),
                max_linf=float(np.abs(D).max()) if D.size else 0.0)


def constraint_violations(Z0, Z_adv) -> dict:
    """Count samples that break the GAMMA-style modification rules."""
    inc, free, lock = constraint_masks()
    D = Z_adv - Z0
    return dict(locked_changed=int((np.abs(D[:, lock]) > 1e-9).any(1).sum()),
                decreased_inc=int((D[:, inc] < -1e-9).any(1).sum()))
