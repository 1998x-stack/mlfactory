from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry
from mlfactory.core.metrics import f1_macro
from mlfactory.utils.sampling import bootstrap_indices
from mlfactory.models.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor

@ModelRegistry.register("bagging_classifier")
class BaggingClassifier(BaseModel):
    """Bagging of decision trees (classification)."""

    def __init__(self, n_estimators: int = 100, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        self.estimators_: list[DecisionTreeClassifier] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggingClassifier":
        X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()
        for i in range(self.n_estimators):
            idx = bootstrap_indices(n, rng)
            tree = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_split=self.min_samples_split, max_features=self.max_features, seed=rng.integers(0, 1<<31))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)  # (n, T)
        # majority vote per row
        out = np.apply_along_axis(lambda row: np.bincount(row.astype(int)).argmax(), axis=1, arr=preds)
        return out.astype(int)

@ModelRegistry.register("bagging_regressor")
class BaggingRegressor(BaseModel):
    """Bagging of decision trees (regression)."""

    def __init__(self, n_estimators: int = 100, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        self.estimators_: list[DecisionTreeRegressor] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggingRegressor":
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float).reshape(-1)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()
        for _ in range(self.n_estimators):
            idx = bootstrap_indices(n, rng)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=self.min_samples_split, max_features=self.max_features, seed=rng.integers(0, 1<<31))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)  # (n, T)
        return np.mean(preds, axis=1)
