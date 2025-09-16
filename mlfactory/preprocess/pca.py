from __future__ import annotations

import numpy as np

from mlfactory.preprocess.base import BaseTransformer
from mlfactory.preprocess.registry import PreprocessRegistry


@PreprocessRegistry.register("pca")
class PCAT(BaseTransformer):
    """PCA via SVD.

    Args:
        n_components: int for number of comps, or float in (0,1] for variance ratio.
        whiten: if True, scale components by 1/sqrt(eigenvalues).
    """

    def __init__(self, n_components: int | float = 0.99, whiten: bool = False) -> None:
        self.n_components = n_components
        self.whiten = bool(whiten)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.singular_values_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "PCAT":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        var = (S ** 2) / (X.shape[0] - 1)
        ratio = var / (var.sum() + 1e-12)

        if isinstance(self.n_components, float):
            cum = np.cumsum(ratio)
            k = int(np.searchsorted(cum, self.n_components) + 1)
        else:
            k = int(self.n_components)
        k = max(1, min(k, Vt.shape[0]))

        self.components_ = Vt[:k]
        self.singular_values_ = S[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        Xc = np.asarray(X, dtype=float) - self.mean_
        Z = Xc @ self.components_.T
        if self.whiten:
            # divide by std (sqrt eigenvalues)
            std = np.sqrt(self.explained_variance_ + 1e-12)
            Z = Z / std
        return Z
