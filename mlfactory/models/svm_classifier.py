from __future__ import annotations

import numpy as np

from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry


@ModelRegistry.register("svm_classifier")
class LinearSVM_OVR(BaseModel):
    """Linear SVM (hinge loss, L2) with OvR multi-class, trained by Pegasos-like SGD.

    中文说明：
    - 采用 Pegasos 随机次梯度优化器优化 L2 正则的 hinge 损失；
    - 多分类使用 OvR，每个类别一个线性分离器；
    - 仅支持线性核（工业工程易控、快速、可扩展）。
    """

    def __init__(
        self,
        fit_intercept: bool = True,
        l2: float = 1.0,          # == 1/C in common SVM notation
        epochs: int = 15,
        batch_size: int = 128,
        seed: int = 42,
    ) -> None:
        self.fit_intercept = bool(fit_intercept)
        self.l2 = float(l2)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.classes_: np.ndarray | None = None
        self.W_: np.ndarray | None = None
        self.b_: np.ndarray | None = None

    def _fit_binary(self, X: np.ndarray, y_pm: np.ndarray) -> tuple[np.ndarray, float]:
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        w = np.zeros(d, dtype=float)
        b = 0.0

        def _minibatches() -> list[np.ndarray]:
            idx = np.arange(n)
            rng.shuffle(idx)
            return [idx[i:i+self.batch_size] for i in range(0, n, self.batch_size)]

        t = 0
        for _ in range(self.epochs):
            for batch in _minibatches():
                t += 1
                eta = 1.0 / (self.l2 * t)  # Pegasos schedule
                Xb, yb = X[batch], y_pm[batch]
                margin = yb * (Xb @ w + (b if self.fit_intercept else 0.0))
                mask = margin < 1.0  # hinge active
                # Subgradient step
                grad_w = self.l2 * w - np.mean((yb[mask, None] * Xb[mask]), axis=0) if np.any(mask) else self.l2 * w
                w = w - eta * grad_w
                if self.fit_intercept:
                    grad_b = -np.mean(yb[mask]) if np.any(mask) else 0.0
                    b = b - eta * grad_b
                # Optional projection for regularization stability
                norm = np.linalg.norm(w)
                bound = 1.0 / np.sqrt(self.l2)
                if norm > bound:
                    w = w * (bound / (norm + 1e-12))
        return w, b

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVM_OVR":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).reshape(-1)
        classes = np.unique(y)
        self.classes_ = classes
        W, b = [], []
        for c in classes:
            y_pm = np.where(y == c, 1.0, -1.0).astype(float)
            wc, bc = self._fit_binary(X, y_pm)
            W.append(wc)
            b.append(bc)
        self.W_ = np.stack(W, axis=1)
        self.b_ = np.array(b)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert self.W_ is not None and self.b_ is not None
        return X @ self.W_ + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        idx = scores.argmax(axis=1)
        assert self.classes_ is not None
        return self.classes_[idx]
