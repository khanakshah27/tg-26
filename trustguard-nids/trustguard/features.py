"""Feature space: log transform + frozen standardisation."""
from __future__ import annotations

import numpy as np

from .config import FEATURES, N_FEATURES


def to_log(raw: np.ndarray) -> np.ndarray:
    """log1p of non-negative raw flow features (heavy-tailed -> well behaved)."""
    return np.log1p(np.clip(np.asarray(raw, dtype=np.float64), 0, None))


class FeatureSpace:
    """Frozen standardiser in log space.

    It is fitted once on the initial *trusted* data and then never changed, so
    drift measurements across model versions are always taken in the same
    coordinate system.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, raw: np.ndarray) -> "FeatureSpace":
        z = to_log(raw)
        self.mean_ = z.mean(axis=0)
        self.std_ = z.std(axis=0)
        self.std_[self.std_ < 1e-6] = 1.0
        return self

    def log(self, raw: np.ndarray) -> np.ndarray:
        return to_log(raw)

    def z(self, raw: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None, "FeatureSpace not fitted"
        return (to_log(raw) - self.mean_) / self.std_


def describe_flow(row: np.ndarray) -> dict:
    return {f: float(v) for f, v in zip(FEATURES, row)}
