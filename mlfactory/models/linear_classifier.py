from __future__ import annotations

from typing import Callable, Tuple

import numpy as np

from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry
from mlfactory.utils.optim import lbfgs_optimize


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40, 40)
    return 1.0 / (1.0 + np.exp(-z))


@ModelRegistry.register("linear_classifier")
class LogisticOVR(BaseModel):
    """Logistic Regression with OvR multi-class strategy and L2.

    优化：L-BFGS-B；对每个类别训练一组二分类器（one-vs-rest）。
    """

    def __init__(
        self,
        fit_intercept: bool = True,
        l2: float = 1.0,
        multi_class: str = "ovr",
        solver: str = "lbfgs",
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        self.fit_intercept = bool(fit_intercept)
        self.l2 = float(l2)
        self.multi_class = str(multi_class)
        self.solver = solver
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.classes_: np.ndarray | None = None
        self.W_: np.ndarray | None = None  # (n_features, n_classes)
        self.b_: np.ndarray | None = None  # (n_classes,)

    def _fit_binary(self, X: np.ndarray, y01: np.ndarray) -> Tuple[np.ndarray, float]:
        n_features = X.shape[1]
        w0 = np.zeros(n_features + (1 if self.fit_intercept else 0), dtype=float)

        def _loss_grad(wb: np.ndarray) -> Tuple[float, np.ndarray]:
            if self.fit_intercept:
                w, b = wb[:-1], wb[-1]
            else:
                w, b = wb, 0.0
            z = X @ w + b
            p = _sigmoid(z)
            # Negative log-likelihood + L2
            eps = 1e-12
            loss = -np.mean(y01 * np.log(p + eps) + (1 - y01) * np.log(1 - p + eps)) + 0.5 * self.l2 * np.sum(w ** 2)
            # gradient
            diff = p - y01
            gw = (X.T @ diff) / X.shape[0] + self.l2 * w
            gb = float(np.mean(diff)) if self.fit_intercept else 0.0
            if self.fit_intercept:
                g = np.concatenate([gw, np.array([gb])])
            else:
                g = gw
            return float(loss), g

        res = lbfgs_optimize(w0, _loss_grad, max_iter=self.max_iter, tol=self.tol)
        if self.fit_intercept:
            return res.x[:-1], float(res.x[-1])
        return res.x, 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticOVR":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).reshape(-1)
        classes = np.unique(y)
        self.classes_ = classes
        W = []
        b = []
        for c in classes:
            y01 = (y == c).astype(float)
            wc, bc = self._fit_binary(X, y01)
            W.append(wc)
            b.append(bc)
        self.W_ = np.stack(W, axis=1)  # (n_features, n_classes)
        self.b_ = np.array(b)          # (n_classes,)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert self.W_ is not None and self.b_ is not None
        return X @ self.W_ + self.b_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        # OvR probabilities via calibrated sigmoid per class then normalize
        P = _sigmoid(scores)
        row_sum = P.sum(axis=1, keepdims=True) + 1e-12
        return P / row_sum

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        idx = scores.argmax(axis=1)
        assert self.classes_ is not None
        return self.classes_[idx]
