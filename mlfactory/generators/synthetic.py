from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd


class GeneratorRegistry:
    """Registry for pluggable synthetic dataset generators."""
    _REG: Dict[str, Callable[..., Tuple[np.ndarray, np.ndarray]]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Callable[..., Tuple[np.ndarray, np.ndarray]]], Callable[..., Tuple[np.ndarray, np.ndarray]]]:
        def _decorator(fn: Callable[..., Tuple[np.ndarray, np.ndarray]]):
            cls._REG[name] = fn
            return fn
        return _decorator

    @classmethod
    def get(cls, name: str) -> Callable[..., Tuple[np.ndarray, np.ndarray]]:
        if name not in cls._REG:
            raise KeyError(f"Generator '{name}' not found. Registered: {list(cls._REG)}")
        return cls._REG[name]


# ---------- Generators ----------

@GeneratorRegistry.register("blobs")
def gen_blobs(
    n_samples: int = 1000,
    n_features: int = 2,
    n_classes: int = 3,
    cluster_std: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Multiclass Gaussian blobs (classification)."""
    rng = np.random.default_rng(seed)
    X = np.empty((n_samples, n_features), dtype=float)
    y = np.empty((n_samples,), dtype=int)
    centers = rng.uniform(-3.0, 3.0, size=(n_classes, n_features))
    counts = np.full(n_classes, n_samples // n_classes, dtype=int)
    counts[: n_samples % n_classes] += 1
    start = 0
    for c, cnt in enumerate(counts):
        cov = (cluster_std ** 2) * np.eye(n_features)
        Xi = rng.multivariate_normal(centers[c], cov, size=cnt)
        X[start:start+cnt] = Xi
        y[start:start+cnt] = c
        start += cnt
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


@GeneratorRegistry.register("bubbles")
def gen_bubbles(
    n_samples: int = 1500,
    n_features: int = 2,
    n_classes: int = 3,
    radii: list[float] | None = None,
    noise: float = 0.08,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Concentric rings (“bubbles”) classification in 2D or projected to n_features.

    - If n_features > 2, remaining dims are Gaussian noise.
    """
    if n_features < 2:
        raise ValueError("bubbles requires n_features >= 2.")
    rng = np.random.default_rng(seed)
    if radii is None:
        radii = [0.8, 1.6, 2.5][:n_classes]
    radii = list(radii)[:n_classes]
    counts = np.full(n_classes, n_samples // n_classes, dtype=int)
    counts[: n_samples % n_classes] += 1
    X = np.empty((n_samples, n_features), dtype=float)
    y = np.empty((n_samples,), dtype=int)
    start = 0
    for c, (r, cnt) in enumerate(zip(radii, counts)):
        angles = rng.uniform(0, 2*np.pi, size=cnt)
        rr = r + rng.normal(scale=noise, size=cnt)
        x1 = rr * np.cos(angles)
        x2 = rr * np.sin(angles)
        Xi = np.stack([x1, x2], axis=1)
        if n_features > 2:
            extra = rng.normal(scale=noise, size=(cnt, n_features - 2))
            Xi = np.hstack([Xi, extra])
        X[start:start+cnt] = Xi
        y[start:start+cnt] = c
        start += cnt
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


@GeneratorRegistry.register("linear_regression")
def gen_linear_regression(
    n_samples: int = 1000,
    n_features: int = 8,
    noise: float = 0.5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Linear regression: y = Xw + ε."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    w = rng.normal(size=(n_features,))
    y = X @ w + rng.normal(scale=noise, size=(n_samples,))
    return X, y


@GeneratorRegistry.register("poly_regression")
def gen_poly_regression(
    n_samples: int = 1000,
    n_features: int = 4,
    poly_degree: int = 3,
    noise: float = 0.5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Polynomial regression in first few dims; remaining dims are linear/noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    # Simple polynomial of x0 and x1
    x0 = X[:, 0]
    x1 = X[:, 1] if n_features > 1 else 0.0
    y = 0.0
    coef = 1.0
    for d in range(1, poly_degree + 1):
        y += coef * (x0 ** d)
        coef *= 0.5
    y += 0.8 * x1 - 0.3 * (x1 ** 2 if poly_degree >= 2 else x1)
    y += rng.normal(scale=noise, size=n_samples)
    return X, y


# ---------- Helper to build DataFrame ----------

def build_dataframe_from_generator(
    name: str,
    params: dict,
    target_col: str,
    seed: int,
) -> pd.DataFrame:
    """Create a DataFrame with features x0..x{d-1} and target column."""
    gen = GeneratorRegistry.get(name)
    X, y = gen(seed=seed, **(params or {}))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
    df[target_col] = y
    return df