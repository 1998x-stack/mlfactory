from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class BaseTransformer(ABC):
    """Base interface for preprocess transformers.

    中文：预处理组件基类，必须实现 fit/transform 接口。
    """

    @abstractmethod
    def fit(self, X: np.ndarray) -> "BaseTransformer":
        ...

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        ...

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
