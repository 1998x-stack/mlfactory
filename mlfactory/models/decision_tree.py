from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry


@dataclass
class _Node:
    feature: int = -1
    threshold: float = 0.0
    left: int = -1
    right: int = -1
    # leaf flags/values
    is_leaf: bool = False
    value: float | None = None          # regression
    class_label: int | None = None      # classification
    class_counts: np.ndarray | None = None
    # impurity bookkeeping
    n_node_samples: int = 0
    impurity: float = 0.0
    impurity_decrease: float = 0.0      # n_node * impurity - sum(children)


def _gini(y: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    labels, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(1.0 - np.sum(p * p))


def _variance(y: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    return float(np.var(y))


def _best_split_classification(X: np.ndarray, y: np.ndarray, features: np.ndarray, min_samples_split: int) -> tuple[int, float, float]:
    parent_imp = _gini(y)
    best_gain, best_feat, best_thr = 0.0, -1, 0.0
    n = X.shape[0]
    for f in features:
        vals = X[:, f]
        uniq = np.unique(vals)
        if uniq.size <= 1:
            continue
        thr_candidates = (uniq[:-1] + uniq[1:]) * 0.5
        for thr in thr_candidates:
            left = y[vals <= thr]
            right = y[vals > thr]
            if left.size < min_samples_split or right.size < min_samples_split:
                continue
            gain = parent_imp - (left.size / n) * _gini(left) - (right.size / n) * _gini(right)
            if gain > best_gain:
                best_gain, best_feat, best_thr = gain, int(f), float(thr)
    return best_feat, best_thr, best_gain


def _best_split_regression(X: np.ndarray, y: np.ndarray, features: np.ndarray, min_samples_split: int) -> tuple[int, float, float]:
    parent_imp = _variance(y)
    best_gain, best_feat, best_thr = 0.0, -1, 0.0
    n = X.shape[0]
    for f in features:
        vals = X[:, f]
        uniq = np.unique(vals)
        if uniq.size <= 1:
            continue
        thr_candidates = (uniq[:-1] + uniq[1:]) * 0.5
        for thr in thr_candidates:
            left = y[vals <= thr]
            right = y[vals > thr]
            if left.size < min_samples_split or right.size < min_samples_split:
                continue
            gain = parent_imp - (left.size / n) * _variance(left) - (right.size / n) * _variance(right)
            if gain > best_gain:
                best_gain, best_feat, best_thr = gain, int(f), float(thr)
    return best_feat, best_thr, best_gain


def _max_features_choice(d: int, max_features) -> int:
    if max_features is None:
        return d
    if isinstance(max_features, str):
        if max_features == "sqrt":
            return max(1, int(np.sqrt(d)))
        if max_features == "log2":
            return max(1, int(np.log2(d)))
        raise ValueError("max_features string must be 'sqrt' or 'log2'")
    if isinstance(max_features, float):
        if max_features <= 0.0 or max_features > 1.0:
            raise ValueError("float max_features must be in (0,1]")
        return max(1, int(np.ceil(d * max_features)))
    if isinstance(max_features, int):
        return max(1, min(d, max_features))
    raise ValueError("Invalid max_features")


class _BaseCART(BaseModel):
    """CART with impurity tracking for feature importances."""

    def __init__(self, task: str, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        self.task = task
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        self.nodes: list[_Node] = []
        self._is_classifier = (task == "classification")
        self.n_features_: int | None = None
        self.classes_: np.ndarray | None = None
        # importances
        self.impurity_importances_sum_: np.ndarray | None = None
        self.feature_importances_: np.ndarray | None = None

    def _append_node(self, node: _Node) -> int:
        self.nodes.append(node)
        return len(self.nodes) - 1

    def _leaf_from_y(self, y: np.ndarray) -> _Node:
        node = _Node(is_leaf=True, n_node_samples=y.size)
        if self._is_classifier:
            counts = np.bincount(y.astype(int))
            node.class_counts = counts
            node.class_label = int(np.argmax(counts)) if counts.size > 0 else 0
            node.impurity = _gini(y)
        else:
            node.value = float(np.mean(y)) if y.size > 0 else 0.0
            node.impurity = _variance(y)
        return node

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator) -> int:
        n = X.shape[0]
        # stop if depth or size small/pure
        if self._is_classifier and np.unique(y).size == 1:
            return self._append_node(self._leaf_from_y(y))
        if self.max_depth is not None and depth >= self.max_depth:
            return self._append_node(self._leaf_from_y(y))
        if n < 2 * self.min_samples_split:
            return self._append_node(self._leaf_from_y(y))

        d = X.shape[1]
        m = _max_features_choice(d, self.max_features)
        feat_idx = rng.choice(d, size=m, replace=False)

        if self._is_classifier:
            f, thr, gain = _best_split_classification(X, y, feat_idx, self.min_samples_split)
            impurity_parent = _gini(y)
        else:
            f, thr, gain = _best_split_regression(X, y, feat_idx, self.min_samples_split)
            impurity_parent = _variance(y)

        if f < 0 or gain <= 0.0:
            return self._append_node(self._leaf_from_y(y))

        left_mask = X[:, f] <= thr
        right_mask = ~left_mask
        yL, yR = y[left_mask], y[right_mask]

        # create split node with impurity bookkeeping
        node_id = self._append_node(_Node(
            feature=int(f),
            threshold=float(thr),
            n_node_samples=n,
            impurity=float(impurity_parent),
            impurity_decrease=float(n * gain),
        ))
        left_id = self._build(X[left_mask], yL, depth + 1, rng)
        right_id = self._build(X[right_mask], yR, depth + 1, rng)
        self.nodes[node_id].left = left_id
        self.nodes[node_id].right = right_id
        return node_id

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BaseCART":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.n_features_ = X.shape[1]
        if self._is_classifier:
            y = y.astype(int)
            self.classes_ = np.unique(y)
        self.nodes.clear()
        rng = np.random.default_rng(self.seed)
        self._build(X, y, depth=0, rng=rng)

        # compute feature importances
        imp = np.zeros(self.n_features_, dtype=float)
        for nd in self.nodes:
            if not nd.is_leaf and nd.feature >= 0:
                imp[nd.feature] += nd.impurity_decrease
        self.impurity_importances_sum_ = imp
        total = float(imp.sum())
        self.feature_importances_ = (imp / total) if total > 0 else imp
        return self

    def _predict_row(self, x: np.ndarray) -> float | int:
        idx = 0
        while True:
            node = self.nodes[idx]
            if node.is_leaf:
                return node.class_label if self._is_classifier else node.value
            idx = node.left if x[node.feature] <= node.threshold else node.right

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = [self._predict_row(row) for row in X]
        return np.array(out, dtype=int if self._is_classifier else float)


@ModelRegistry.register("decision_tree_classifier")
class DecisionTreeClassifier(_BaseCART):
    def __init__(self, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        super().__init__(task="classification", max_depth=max_depth, min_samples_split=min_samples_split, max_features=max_features, seed=seed)


@ModelRegistry.register("decision_tree_regressor")
class DecisionTreeRegressor(_BaseCART):
    def __init__(self, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        super().__init__(task="regression", max_depth=max_depth, min_samples_split=min_samples_split, max_features=max_features, seed=seed)
