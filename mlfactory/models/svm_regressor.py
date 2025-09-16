from __future__ import annotations

from typing import Tuple

import numpy as np

from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry


@ModelRegistry.register("svm_regressor")
class LinearSVR(BaseModel):
    """Linear ε-SVR in the primal with L2 regularization, optimized by subgradient SGD.

    损失函数：
        0.5 * ||w||^2 * l2 + C * mean( max(0, |y - (w^T x + b)| - epsilon) )

    说明：
        - 仅线性核；
        - 使用次梯度，简单稳定，适合工程快速落地；
        - 参数：l2 (正则强度), C (惩罚系数), epsilon (ε 范围)。
    """

    def __init__(
        self,
        fit_intercept: bool = True,
        l2: float = 1.0,
        C: float = 1.0,
        epsilon: float = 0.1,
        epochs: int = 15,
        batch_size: int = 128,
        seed: int = 42,
    ) -> None:
        self.fit_intercept = bool(fit_intercept)
        self.l2 = float(l2)
        self.C = float(C)
        self.epsilon = float(epsilon)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def _subgrad(self, r: np.ndarray) -> np.ndarray:
        """Subgradient of epsilon-insensitive absolute loss, elementwise."""
        # loss = max(0, |r| - epsilon)
        g = np.zeros_like(r)
        pos = r > self.epsilon
        neg = r < -self.epsilon
        g[pos] = 1.0
        g[neg] = -1.0
        return g

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVR":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        w = np.zeros(d, dtype=float)
        b = 0.0

        def _batches():
            idx = np.arange(n)
            rng.shuffle(idx)
            for i in range(0, n, self.batch_size):
                yield idx[i:i+self.batch_size]

        t = 0
        for _ in range(self.epochs):
            for batch in _batches():
                t += 1
                eta = 1.0 / (self.l2 * t)  # schedule similar to Pegasos, works well in practice
                Xb, yb = X[batch], y[batch]
                r = (Xb @ w + (b if self.fit_intercept else 0.0)) - yb  # prediction residual
                g_eps = self._subgrad(r)  # shape (m,)
                # grads
                gw = self.l2 * w + self.C * (Xb.T @ g_eps) / Xb.shape[0]
                gb = self.C * float(np.mean(g_eps)) if self.fit_intercept else 0.0
                # update
                w -= eta * gw
                if self.fit_intercept:
                    b -= eta * gb
                # projection (optional)
                norm = np.linalg.norm(w)
                bound = 1.0 / np.sqrt(self.l2)
                if norm > bound:
                    w = w * (bound / (norm + 1e-12))

        self.coef_ = w
        self.intercept_ = b
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return X @ self.coef_ + (self.intercept_ if self.fit_intercept else 0.0)
