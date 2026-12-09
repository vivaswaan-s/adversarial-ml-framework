"""Dataset loading, splitting and the feature space used by every model.

All models and attacks work in a single standardised space ``z``:

    raw x  --(log1p on byte-size features)-->  t  --(StandardScaler)-->  z

Attacks perturb ``z`` and are then *projected* back onto the set of valid
feature vectors (``FeatureSpace.project``): values are mapped back to raw
units, clipped to the range observed in the training data, rounded where the
feature is an integer or a flag, and transformed forward again. This keeps
every adversarial example a syntactically valid feature vector.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import config as C


@dataclass
class DatasetSplit:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    info: dict


def load_dataset(path=C.DATA_PATH) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    missing = [c for c in C.FEATURE_NAMES + [C.LABEL] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    n_raw = len(df)
    df = df[C.FEATURE_NAMES + [C.LABEL]]
    n_nan = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    info = dict(source=path.name, rows_raw=n_raw, rows_with_missing=n_nan,
                duplicates_removed=n_dup, rows=len(df))
    return df, info


def split_dataset(df: pd.DataFrame, info: dict, seed: int = C.SEED) -> DatasetSplit:
    X = df[C.FEATURE_NAMES].to_numpy(dtype=float)
    y = df[C.LABEL].to_numpy(dtype=int)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=C.SPLIT.test_size, stratify=y, random_state=seed)
    val_frac = C.SPLIT.val_size / (1 - C.SPLIT.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_frac, stratify=y_tmp, random_state=seed)

    def counts(v):
        return dict(total=int(len(v)), benign=int((v == 0).sum()), malware=int((v == 1).sum()))

    info = dict(info, train=counts(y_train), val=counts(y_val), test=counts(y_test))
    return DatasetSplit(X_train, y_train, X_val, y_val, X_test, y_test, info)


class FeatureSpace:
    """Maps raw feature vectors to the standardised space and back."""

    def __init__(self):
        self.kinds = np.array([f.kind for f in C.FEATURES])
        self.is_size = self.kinds == "size"
        self.is_round = np.isin(self.kinds, ["bin", "int", "size"])
        self.scaler = StandardScaler()
        self.lo = self.hi = None

    # -- fitting -----------------------------------------------------------
    def fit(self, X_raw: np.ndarray) -> "FeatureSpace":
        self.lo = X_raw.min(axis=0)
        self.hi = X_raw.max(axis=0)
        ent = self.kinds == "ent"
        self.lo[ent], self.hi[ent] = 0.0, 8.0
        self.scaler.fit(self._t(X_raw))
        return self

    # -- transforms --------------------------------------------------------
    def _t(self, X_raw):
        T = np.array(X_raw, dtype=float, copy=True)
        T[:, self.is_size] = np.log1p(np.clip(T[:, self.is_size], 0, None))
        return T

    def _t_inv(self, T):
        X = np.array(T, dtype=float, copy=True)
        X[:, self.is_size] = np.expm1(X[:, self.is_size])
        return X

    def to_z(self, X_raw):
        return self.scaler.transform(self._t(np.atleast_2d(X_raw)))

    def to_raw(self, Z):
        return self._t_inv(self.scaler.inverse_transform(np.atleast_2d(Z)))

    @property
    def sigma(self):
        """Std-dev of each feature in transformed units (1 z-unit = 1 sigma)."""
        return self.scaler.scale_

    # -- projection onto valid feature vectors -----------------------------
    def _raw_bounds(self, ref_raw=None):
        """Valid raw interval: training range, widened per row so that a
        sample's own original values always remain valid."""
        if ref_raw is None:
            return self.lo, self.hi
        ref_raw = np.atleast_2d(ref_raw)
        return np.minimum(self.lo, ref_raw), np.maximum(self.hi, ref_raw)

    def project_raw(self, X_raw, ref_raw=None):
        lo, hi = self._raw_bounds(ref_raw)
        X = np.clip(np.atleast_2d(X_raw), lo, hi)
        X[:, self.is_round] = np.round(X[:, self.is_round])
        return X

    def project(self, Z, ref=None):
        ref_raw = None if ref is None else self.to_raw(ref)
        return self.to_z(self.project_raw(self.to_raw(Z), ref_raw))

    def bounds_z(self, ref=None):
        """Valid interval in z-space (the transform is monotone). With ``ref``
        the bounds are per row (n, d)."""
        lo, hi = self._raw_bounds(None if ref is None else self.to_raw(ref))
        a, b = self.to_z(np.atleast_2d(lo)), self.to_z(np.atleast_2d(hi))
        a, b = np.minimum(a, b), np.maximum(a, b)
        return (a[0], b[0]) if ref is None else (a, b)

    def check_valid_raw(self, X_raw, ref_raw=None, tol=1e-6) -> np.ndarray:
        """Boolean per row: inside the valid range and integral where required."""
        X = np.atleast_2d(X_raw)
        lo, hi = self._raw_bounds(ref_raw)
        rel = tol * np.maximum(1.0, np.abs(hi))
        in_range = ((X >= lo - rel) & (X <= hi + rel)).all(axis=1)
        integral = (np.abs(X[:, self.is_round] - np.round(X[:, self.is_round])) < 1e-3).all(axis=1)
        return in_range & integral
