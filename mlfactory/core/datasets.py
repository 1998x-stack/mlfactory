from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd

from mlfactory.generators import build_dataframe_from_generator


def load_dataframe(path: Path) -> pd.DataFrame:
    """Load CSV into DataFrame with dtype inference."""
    return pd.read_csv(path)


def train_test_split_df(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic split by permutation."""
    n = len(df)
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    cut = int(n * (1.0 - test_size))
    tr = df.iloc[idx[:cut]].reset_index(drop=True)
    te = df.iloc[idx[cut:]].reset_index(drop=True)
    return tr, te


def extract_xy(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Optional[List[str]] = None
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract feature matrix X and target y from a DataFrame."""
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target_col].to_numpy()
    return X, y, feature_cols


def maybe_build_dataframe(
    data_cfg: Dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """Return a DataFrame from CSV or a configured generator.

    DATA:
      source: "csv" | "generator"
      csv_path: "path.csv"
      target: "y"
      generator:
        name: "blobs" | "bubbles" | "linear_regression" | "poly_regression"
        params: {...}
    """
    source = data_cfg.get("source", "csv")
    target_col = data_cfg["target"]
    if source == "generator":
        gen_cfg = data_cfg.get("generator", {})
        name = gen_cfg.get("name", "blobs")
        params = gen_cfg.get("params", {}) or {}
        return build_dataframe_from_generator(name=name, params=params, target_col=target_col, seed=seed)
    else:
        csv_path = Path(data_cfg["csv_path"])
        return load_dataframe(csv_path)
