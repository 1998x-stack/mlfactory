from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
from scipy.optimize import minimize


@dataclass
class LBFGSResult:
    x: np.ndarray
    success: bool
    n_iter: int
    fun: float


def lbfgs_optimize(
    x0: np.ndarray,
    func_grad: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    max_iter: int = 500,
    tol: float = 1e-6,
) -> LBFGSResult:
    """Convenience wrapper for SciPy's L-BFGS-B.

    Args:
        x0: Initial parameter vector.
        func_grad: Callable returning (loss, gradient).
        max_iter: Max iterations.
        tol: Convergence tolerance.

    Returns:
        LBFGSResult
    """

    def _fun(x: np.ndarray) -> float:
        f, _ = func_grad(x)
        return float(f)

    def _jac(x: np.ndarray) -> np.ndarray:
        _, g = func_grad(x)
        return g.astype(float)

    res = minimize(
        _fun,
        x0,
        method="L-BFGS-B",
        jac=_jac,
        options={"maxiter": max_iter, "ftol": tol},
    )
    return LBFGSResult(x=res.x, success=bool(res.success), n_iter=res.nit, fun=float(res.fun))
