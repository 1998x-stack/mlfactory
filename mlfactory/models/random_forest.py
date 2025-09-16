from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry
from mlfactory.models.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor
from mlfactory.utils.sampling import bootstrap_indices

def _rf_max_features_default(task: str, d: int, max_features):
    if max_features is not None:
        return max_features
    # defaults: sqrt(d) for classification, d for regression (common practice)
    return "sqrt" if task == "classification" else d

@ModelRegistry.register("random_forest_classifier")
class RandomForestClassifier(BaseModel):
    """Random Forest (classification): bagging + feature subsampling at each split."""
    def __init__(self, n_estimators: int = 100, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        self.estimators_: list[DecisionTreeClassifier] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int)
        d = X.shape[1]
        maxf = _rf_max_features_default("classification", d, self.max_features)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()
        for _ in range(self.n_estimators):
            idx = bootstrap_indices(n, rng)
            tree = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_split=self.min_samples_split, max_features=maxf, seed=rng.integers(0, 1<<31))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)
        out = np.apply_along_axis(lambda row: np.bincount(row.astype(int)).argmax(), axis=1, arr=preds)
        return out.astype(int)

@ModelRegistry.register("random_forest_regressor")
class RandomForestRegressor(BaseModel):
    """Random Forest (regression)."""
    def __init__(self, n_estimators: int = 100, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        self.estimators_: list[DecisionTreeRegressor] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRegressor":
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float).reshape(-1)
        d = X.shape[1]
        maxf = _rf_max_features_default("regression", d, self.max_features)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()
        for _ in range(self.n_estimators):
            idx = bootstrap_indices(n, rng)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=self.min_samples_split, max_features=maxf, seed=rng.integers(0, 1<<31))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)
        return np.mean(preds, axis=1)
