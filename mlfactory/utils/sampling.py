from __future__ import annotations
import numpy as np

def bootstrap_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return bootstrap sample indices [0..n-1] with replacement."""
    return rng.integers(0, n, size=n, dtype=int)
