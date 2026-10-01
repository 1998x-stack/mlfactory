from __future__ import annotations

from typing import Callable, Generator, Iterable, List, Tuple

import numpy as np

from mlfactory.core.registry import ModelRegistry


class StratifiedKFold:
    """Simple Stratified K-Fold splitter.

    Preserves label proportions in each fold. Labels must be 1D integers or strings.

    Args:
        n_splits: number of folds (>=2)
        shuffle: shuffle within each class before splitting
        random_state: RNG seed used when shuffle=True
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int | None = 42) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.random_state = random_state

    def split(self, X: np.ndarray, y: np.ndarray) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        y = np.asarray(y)
        n = y.shape[0]
        rng = np.random.default_rng(self.random_state) if self.shuffle else None

        # indices for each class
        folds: List[List[int]] = [[] for _ in range(self.n_splits)]
        for cls in np.unique(y):
            cls_idx = np.flatnonzero(y == cls)
            if self.shuffle and rng is not None:
                rng.shuffle(cls_idx)
            # round-robin distribute to keep sizes balanced
            for j, idx in enumerate(cls_idx):
                folds[j % self.n_splits].append(int(idx))

        # yield folds
        all_idx = np.arange(n)
        for j in range(self.n_splits):
            val_idx = np.array(sorted(folds[j]), dtype=int)
            train_mask = np.ones(n, dtype=bool)
            train_mask[val_idx] = False
            train_idx = all_idx[train_mask]
            yield train_idx, val_idx


def cross_val_score(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
    model_params: dict | None = None,
) -> Tuple[float, List[float]]:
    """Evaluate a registered model with StratifiedKFold and return (mean, per_fold_scores)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed)
    Model = ModelRegistry.get(model_name)
    scores: List[float] = []
    for tr_idx, va_idx in skf.split(X, y):
        m = Model(**(model_params or {}))
        m.fit(X[tr_idx], y[tr_idx])
        y_hat = m.predict(X[va_idx])
        scores.append(float(metric(y[va_idx], y_hat)))
    return float(np.mean(scores)), scores
