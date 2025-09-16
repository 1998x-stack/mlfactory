from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry

@ModelRegistry.register("knn_regressor")
class KNNRegressor(BaseModel):
    """K-Nearest Neighbors (regression)."""

    def __init__(self, n_neighbors: int = 5, weights: str = "uniform", eps: float = 1e-8):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.eps = float(eps)
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNRegressor":
        self._X = np.asarray(X, dtype=float)
        self._y = np.asarray(y, dtype=float).reshape(-1)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._X is not None and self._y is not None
        Xq = np.asarray(X, dtype=float)
        d2 = ((Xq[:, None, :] - self._X[None, :, :]) ** 2).sum(axis=2)
        d = np.sqrt(d2)
        idx = np.argpartition(d, self.n_neighbors, axis=1)[:, : self.n_neighbors]
        row_idx = np.arange(Xq.shape[0])[:, None]
        neigh_d = d[row_idx, idx]
        neigh_y = self._y[idx]
        if self.weights == "uniform":
            return neigh_y.mean(axis=1)
        w = 1.0 / (neigh_d + self.eps)
        w_sum = w.sum(axis=1, keepdims=True) + 1e-12
        return (w * neigh_y).sum(axis=1) / w_sum.reshape(-1)
