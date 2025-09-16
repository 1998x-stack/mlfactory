from __future__ import annotations

import numpy as np

from mlfactory.preprocess.base import BaseTransformer
from mlfactory.preprocess.registry import PreprocessRegistry


@PreprocessRegistry.register("standard_scaler")
class StandardScalerT(BaseTransformer):
    """Mean-variance scaling."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScalerT":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-12] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.std_


@PreprocessRegistry.register("minmax_scaler")
class MinMaxScalerT(BaseTransformer):
    """MinMax scaling to [0, 1]."""

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.feature_range = feature_range
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "MinMaxScalerT":
        X = np.asarray(X, dtype=float)
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.min_ is not None and self.max_ is not None
        X = np.asarray(X, dtype=float)
        data_range = self.max_ - self.min_
        data_range[data_range < 1e-12] = 1.0
        a, b = self.feature_range
        Z = (X - self.min_) / data_range
        return a + Z * (b - a)


@PreprocessRegistry.register("robust_scaler")
class RobustScalerT(BaseTransformer):
    """Robust scaling using median and IQR (quantile range)."""

    def __init__(self, q_min: float = 25.0, q_max: float = 75.0) -> None:
        self.q_min = q_min
        self.q_max = q_max
        self.median_: np.ndarray | None = None
        self.iqr_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "RobustScalerT":
        X = np.asarray(X, dtype=float)
        self.median_ = np.median(X, axis=0)
        q1 = np.percentile(X, self.q_min, axis=0)
        q3 = np.percentile(X, self.q_max, axis=0)
        self.iqr_ = q3 - q1
        self.iqr_[self.iqr_ < 1e-12] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.median_ is not None and self.iqr_ is not None
        X = np.asarray(X, dtype=float)
        return (X - self.median_) / self.iqr_
