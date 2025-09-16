from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry

@ModelRegistry.register("knn_classifier")
class KNNClassifier(BaseModel):
    """K-Nearest Neighbors (classification).

    Args:
        n_neighbors: k
        weights: 'uniform' or 'distance' (1 / (d + eps))
    """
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
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        self._X = np.asarray(X, dtype=float)
        self._y = np.asarray(y).astype(int).reshape(-1)
        self.classes_ = np.unique(self._y)
        return self

    def _vote(self, idx: np.ndarray, dists: np.ndarray) -> int:
        neigh_y = self._y[idx]
        if self.weights == "uniform":
            # majority vote
            counts = np.bincount(neigh_y, minlength=int(self.classes_.max()) + 1)
            return int(np.argmax(counts))
        # distance weights
        w = 1.0 / (dists + self.eps)
        # aggregate weight per label
        max_label = int(self.classes_.max())
        agg = np.zeros(max_label + 1, dtype=float)
        for lab, ww in zip(neigh_y, w):
            agg[int(lab)] += ww
        return int(np.argmax(agg))

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._X is not None and self._y is not None
        Xq = np.asarray(X, dtype=float)
        # Compute pairwise distances in batches to save memory if needed
        n, m = Xq.shape[0], self._X.shape[0]
        # Simple full distance for clarity
        d2 = ((Xq[:, None, :] - self._X[None, :, :]) ** 2).sum(axis=2)
        d = np.sqrt(d2)
        idx = np.argpartition(d, self.n_neighbors, axis=1)[:, : self.n_neighbors]
        # gather distances for weighting
        row_idx = np.arange(n)[:, None]
        neigh_d = d[row_idx, idx]
        preds = np.empty(n, dtype=int)
        for i in range(n):
            preds[i] = self._vote(idx[i], neigh_d[i])
        return preds
