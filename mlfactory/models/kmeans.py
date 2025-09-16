from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry

def _euclid2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # squared distances between all pairs rows of a and centers b
    # a: (n, d), b: (k, d) -> (n, k)
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)

def _kmeans_plus_plus_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=float)
    # choose first center uniformly
    idx0 = rng.integers(0, n)
    centers[0] = X[idx0]
    # choose remaining
    d2 = _euclid2(X, centers[:1]).reshape(-1)
    for i in range(1, k):
        probs = d2 / (d2.sum() + 1e-12)
        idx = rng.choice(n, p=probs)
        centers[i] = X[idx]
        d2 = np.minimum(d2, _euclid2(X, centers[i:i+1]).reshape(-1))
    return centers

@ModelRegistry.register("kmeans")
class KMeans(BaseModel):
    """K-Means clustering with k-means++ init and multiple restarts."""

    def __init__(self, n_clusters: int = 8, n_init: int = 10, max_iter: int = 300, tol: float = 1e-4, seed: int = 42):
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.seed = int(seed)
        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "KMeans":
        X = np.asarray(X, dtype=float)
        best_inertia = np.inf
        best_centers = None
        best_labels = None
        rng_master = np.random.default_rng(self.seed)
        for r in range(self.n_init):
            centers = _kmeans_plus_plus_init(X, self.n_clusters, rng_master)
            last_inertia = np.inf
            for it in range(self.max_iter):
                d2 = _euclid2(X, centers)
                labels = np.argmin(d2, axis=1)
                inertia = float(np.sum(d2[np.arange(X.shape[0]), labels]))
                # update centers
                new_centers = np.copy(centers)
                for k in range(self.n_clusters):
                    mk = labels == k
                    if np.any(mk):
                        new_centers[k] = X[mk].mean(axis=0)
                    else:
                        # re-seed an empty cluster
                        new_centers[k] = X[rng_master.integers(0, X.shape[0])]
                if abs(last_inertia - inertia) <= self.tol * (1.0 + last_inertia):
                    centers = new_centers
                    last_inertia = inertia
                    break
                centers = new_centers
                last_inertia = inertia
            if last_inertia < best_inertia:
                best_inertia = last_inertia
                best_centers = centers
                best_labels = labels
        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = float(best_inertia)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.cluster_centers_ is not None
        d2 = _euclid2(np.asarray(X, dtype=float), self.cluster_centers_)
        return np.argmin(d2, axis=1)