from __future__ import annotations

from typing import List, Tuple

import numpy as np

from mlfactory.preprocess.registry import PreprocessRegistry
from mlfactory.preprocess.base import BaseTransformer


class Pipeline:
    """Composable preprocess pipeline.

    Args:
        steps: list of (name, params) dicts from config.
    """

    def __init__(self, steps: List[dict] | None = None) -> None:
        self.steps_cfg: List[dict] = steps or []
        self.steps_: List[Tuple[str, BaseTransformer]] = []

    def _instantiate(self) -> None:
        self.steps_.clear()
        for item in self.steps_cfg:
            name = item["name"]
            params = item.get("params", {}) or {}
            T = PreprocessRegistry.get(name)
            self.steps_.append((name, T(**params)))

    def fit(self, X: np.ndarray) -> "Pipeline":
        self._instantiate()
        Z = X
        for _, tr in self.steps_:
            Z = tr.fit_transform(Z)
        self._Zshape = Z.shape  # for debug
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = X
        for _, tr in self.steps_:
            Z = tr.transform(Z)
        return Z

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self._instantiate()
        Z = X
        for _, tr in self.steps_:
            Z = tr.fit_transform(Z)
        self._Zshape = Z.shape
        return Z
