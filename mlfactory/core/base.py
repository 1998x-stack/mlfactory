from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol

import numpy as np


class BaseModel(ABC):
    """Base interface for all models.

    All models must implement fit() and predict().

    中文说明：
    - 所有模型需实现 `fit` 与 `predict` 方法；
    - 可选实现 `decision_function` / `predict_proba` 以便分类可视化或阈值化。
    """

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseModel":
        """Train model on features X and targets y.

        Args:
            X: (n_samples, n_features)
            y: (n_samples,)

        Returns:
            self
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict outputs for features X."""
        raise NotImplementedError

    # Optional classification helpers
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return raw scores; override in linear models if applicable."""
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probabilities; override for logistic regression."""
        raise NotImplementedError
