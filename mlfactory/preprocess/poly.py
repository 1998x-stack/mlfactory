from __future__ import annotations

import itertools
import numpy as np

from mlfactory.preprocess.base import BaseTransformer
from mlfactory.preprocess.registry import PreprocessRegistry


@PreprocessRegistry.register("poly_features")
class PolynomialFeaturesT(BaseTransformer):
    """Polynomial feature expansion up to degree d.

    Args:
        degree: max polynomial degree (>=1).
        include_bias: whether to include 1 as a feature.
        interaction_only: if True, no power > 1 on any single feature.
    """

    def __init__(self, degree: int = 2, include_bias: bool = True, interaction_only: bool = False) -> None:
        if degree < 1:
            raise ValueError("degree must be >= 1")
        self.degree = int(degree)
        self.include_bias = bool(include_bias)
        self.interaction_only = bool(interaction_only)
        self._combinations: list[tuple[int, ...]] | None = None
        self.n_input_features_: int | None = None

    def fit(self, X: np.ndarray) -> "PolynomialFeaturesT":
        X = np.asarray(X, dtype=float)
        n_features = X.shape[1]
        self.n_input_features_ = n_features
        combs: list[tuple[int, ...]] = []
        # Build combinations of feature indices with repetitions allowed up to degree
        # If interaction_only, use combinations without replacement.
        for d in range(0 if self.include_bias else 1, self.degree + 1):
            if d == 0:
                combs.append(())
                continue
            if self.interaction_only:
                for c in itertools.combinations(range(n_features), d):
                    combs.append(c)
            else:
                for c in itertools.combinations_with_replacement(range(n_features), d):
                    combs.append(c)
        self._combinations = combs
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self._combinations is not None and self.n_input_features_ is not None
        X = np.asarray(X, dtype=float)
        feats = []
        for comb in self._combinations:
            if len(comb) == 0:
                feats.append(np.ones((X.shape[0], 1), dtype=float))
            else:
                z = np.ones(X.shape[0], dtype=float)
                for idx in comb:
                    z *= X[:, idx]
                feats.append(z.reshape(-1, 1))
        return np.hstack(feats)
