from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry
from mlfactory.models.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor
from mlfactory.utils.sampling import bootstrap_indices


def _rf_max_features_default(task: str, d: int, max_features):
    if max_features is not None:
        return max_features
    return "sqrt" if task == "classification" else d


@ModelRegistry.register("random_forest_classifier")
class RandomForestClassifier(BaseModel):
    """Random Forest (classification) with OOB early stopping & feature importances."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        max_features=None,
        seed: int = 42,
        # OOB early stopping
        oob_early_stop: bool = False,
        oob_eval_every: int = 5,
        oob_patience: int = 10,
        oob_min_delta: float = 0.0,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        # OOB
        self.oob_early_stop = bool(oob_early_stop)
        self.oob_eval_every = int(oob_eval_every)
        self.oob_patience = int(oob_patience)
        self.oob_min_delta = float(oob_min_delta)

        self.estimators_: list[DecisionTreeClassifier] = []
        self.n_estimators_fitted_: int = 0
        self.oob_score_: float | None = None
        self.oob_history_: list[tuple[int, float]] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int)
        n, d = X.shape
        k = int(np.max(y)) + 1
        maxf = _rf_max_features_default("classification", d, self.max_features)
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()

        # OOB accumulators
        votes = np.zeros((n, k), dtype=float)

        # importances accumulator (unnormalized)
        imp_sum = np.zeros(d, dtype=float)

        best = -np.inf
        bad = 0

        for t in range(1, self.n_estimators + 1):
            idx = bootstrap_indices(n, rng)
            oob_mask = np.ones(n, dtype=bool); oob_mask[idx] = False
            oob_idx = np.flatnonzero(oob_mask)

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=maxf,
                seed=rng.integers(0, 1 << 31),
            )
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
            if tree.impurity_importances_sum_ is not None:
                imp_sum += tree.impurity_importances_sum_

            if self.oob_early_stop and oob_idx.size > 0:
                y_hat = tree.predict(X[oob_idx]).astype(int)
                votes[oob_idx, y_hat] += 1.0
                if t % self.oob_eval_every == 0:
                    seen = votes.sum(axis=1) > 0
                    if np.any(seen):
                        preds = votes[seen].argmax(axis=1)
                        score = float(np.mean(preds == y[seen]))
                        self.oob_history_.append((t, score))
                        if score > best + self.oob_min_delta:
                            best = score; bad = 0
                        else:
                            bad += 1
                            if bad >= self.oob_patience:
                                break

        self.n_estimators_fitted_ = len(self.estimators_)
        # finalize OOB
        if self.oob_early_stop:
            seen = votes.sum(axis=1) > 0
            if np.any(seen):
                preds = votes[seen].argmax(axis=1)
                self.oob_score_ = float(np.mean(preds == y[seen]))

        # finalize importances
        total = float(imp_sum.sum())
        self.feature_importances_ = (imp_sum / total) if total > 0 else imp_sum
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)
        out = np.apply_along_axis(lambda row: np.bincount(row.astype(int)).argmax(), axis=1, arr=preds)
        return out.astype(int)


@ModelRegistry.register("random_forest_regressor")
class RandomForestRegressor(BaseModel):
    """Random Forest (regression) with OOB early stopping & feature importances."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        max_features=None,
        seed: int = 42,
        # OOB early stopping
        oob_early_stop: bool = False,
        oob_eval_every: int = 5,
        oob_patience: int = 10,
        oob_min_delta: float = 0.0,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        # OOB
        self.oob_early_stop = bool(oob_early_stop)
        self.oob_eval_every = int(oob_eval_every)
        self.oob_patience = int(oob_patience)
        self.oob_min_delta = float(oob_min_delta)

        self.estimators_: list[DecisionTreeRegressor] = []
        self.n_estimators_fitted_: int = 0
        self.oob_mse_: float | None = None
        self.oob_history_: list[tuple[int, float]] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRegressor":
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float).reshape(-1)
        n, d = X.shape
        maxf = _rf_max_features_default("regression", d, self.max_features)
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()

        # OOB accumulators
        sum_pred = np.zeros(n, dtype=float)
        count = np.zeros(n, dtype=int)

        # importances accumulator
        imp_sum = np.zeros(d, dtype=float)

        best = np.inf
        bad = 0

        for t in range(1, self.n_estimators + 1):
            idx = bootstrap_indices(n, rng)
            oob_mask = np.ones(n, dtype=bool); oob_mask[idx] = False
            oob_idx = np.flatnonzero(oob_mask)

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=maxf,
                seed=rng.integers(0, 1 << 31),
            )
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
            if tree.impurity_importances_sum_ is not None:
                imp_sum += tree.impurity_importances_sum_

            if self.oob_early_stop and oob_idx.size > 0:
                y_hat = tree.predict(X[oob_idx])
                sum_pred[oob_idx] += y_hat
                count[oob_idx] += 1
                if t % self.oob_eval_every == 0:
                    seen = count > 0
                    if np.any(seen):
                        preds = sum_pred[seen] / np.maximum(count[seen], 1)
                        mse = float(np.mean((preds - y[seen]) ** 2))
                        self.oob_history_.append((t, mse))
                        if mse < (best - self.oob_min_delta):
                            best = mse; bad = 0
                        else:
                            bad += 1
                            if bad >= self.oob_patience:
                                break

        self.n_estimators_fitted_ = len(self.estimators_)
        if self.oob_early_stop:
            seen = count > 0
            if np.any(seen):
                preds = sum_pred[seen] / np.maximum(count[seen], 1)
                self.oob_mse_ = float(np.mean((preds - y[seen]) ** 2))

        total = float(imp_sum.sum())
        self.feature_importances_ = (imp_sum / total) if total > 0 else imp_sum
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)
        return np.mean(preds, axis=1)
