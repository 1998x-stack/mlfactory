from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry
from mlfactory.utils.optim import lbfgs_optimize


@ModelRegistry.register("linear_regression")
class LinearRegression(BaseModel):
    """Linear regression with optional L2 (Ridge) and two solvers.

    - If l2 == 0 and fit_intercept: uses closed-form normal equations (adds bias column).
    - If l2 > 0 or solver == 'lbfgs': optimize squared loss via L-BFGS-B.

    中文说明：
    - 纯 OLS 情况采用解析解；含 L2 或强制使用 L-BFGS 采用数值优化。
    """

    def __init__(
        self,
        fit_intercept: bool = True,
        l2: float = 0.0,
        solver: str = "auto",
        max_iter: int = 2000,
        tol: float = 1e-6,
    ) -> None:
        self.fit_intercept = bool(fit_intercept)
        self.l2 = float(l2)
        self.solver = solver
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.coef_: Optional[np.ndarray] = None  # (n_features,)
        self.intercept_: float = 0.0

    def _augment(self, X: np.ndarray) -> np.ndarray:
        if not self.fit_intercept:
            return X
        ones = np.ones((X.shape[0], 1), dtype=float)
        return np.hstack([X, ones])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if (self.solver == "auto" and self.l2 == 0.0) or self.solver == "normal":
            # Normal equations
            Xb = self._augment(X)
            A = Xb.T @ Xb
            b = Xb.T @ y
            # Ridge if l2>0 even in normal (fallback)
            if self.l2 > 0.0:
                A = A + self.l2 * np.eye(A.shape[0])
            w = np.linalg.pinv(A) @ b
            if self.fit_intercept:
                self.coef_ = w[:-1]
                self.intercept_ = float(w[-1])
            else:
                self.coef_ = w
                self.intercept_ = 0.0
            return self

        # L-BFGS-B on squared loss + L2
        n_features = X.shape[1]
        w0 = np.zeros(n_features + (1 if self.fit_intercept else 0), dtype=float)

        def _loss_grad(wb: np.ndarray) -> Tuple[float, np.ndarray]:
            if self.fit_intercept:
                w, b = wb[:-1], wb[-1]
            else:
                w, b = wb, 0.0
            resid = X @ w + b - y
            loss = 0.5 * np.mean(resid ** 2) + 0.5 * self.l2 * np.sum(w ** 2)
            # gradients
            gw = (X.T @ resid) / X.shape[0] + self.l2 * w
            gb = float(np.mean(resid)) if self.fit_intercept else 0.0
            if self.fit_intercept:
                g = np.concatenate([gw, np.array([gb])])
            else:
                g = gw
            return float(loss), g

        res = lbfgs_optimize(w0, _loss_grad, max_iter=self.max_iter, tol=self.tol)
        wb = res.x
        if self.fit_intercept:
            self.coef_ = wb[:-1]
            self.intercept_ = float(wb[-1])
        else:
            self.coef_ = wb
            self.intercept_ = 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return X @ self.coef_ + self.intercept_