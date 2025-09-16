from __future__ import annotations

import argparse
from typing import Any, Dict, List

import numpy as np
import yaml
from loguru import logger

from mlfactory.core.datasets import train_test_split_df, extract_xy, maybe_build_dataframe
from mlfactory.core.metrics import (accuracy_score, f1_macro, mae, mse, r2_score, inertia_from_labels)
from mlfactory.core.registry import ModelRegistry
from mlfactory.core.trainers import set_seed
from mlfactory.preprocess.pipeline import Pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="mlfactory: pluggable ML from scratch.")
    parser.add_argument("--cfg", type=str, required=True, help="YAML config path.")
    return parser.parse_args()


def _features_only(df, target_key: str | None) -> tuple[np.ndarray, List[str]]:
    # If no target or target not in df, use all numeric columns as X
    if not target_key or target_key not in df.columns:
        feats = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
        X = df[feats].to_numpy(dtype=float)
        return X, feats
    # else drop given target
    feats = [c for c in df.columns if c != target_key]
    X = df[feats].to_numpy(dtype=float)
    return X, feats


def main() -> None:
    args = parse_args()
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    logger.remove()
    logger.add(lambda msg: print(msg, end=""), level=cfg.get("LOG", {}).get("level", "INFO"))

    seed = int(cfg.get("SEED", 42))
    set_seed(seed)

    task = cfg["TASK"]
    data_cfg = cfg["DATA"]
    df = maybe_build_dataframe(data_cfg, seed)

    if task == "clustering":
        # No y; ignore "target" if present
        X, feat_cols = _features_only(df, data_cfg.get("target"))
        pipe_cfg = cfg.get("PREPROCESS", {}).get("steps", [])
        if pipe_cfg:
            pipe = Pipeline(steps=pipe_cfg)
            X = pipe.fit_transform(X)
            logger.info(f"[Preprocess] Applied pipeline, shape -> {X.shape}")
        model_name = cfg["MODEL"]["name"]
        params = cfg["MODEL"].get("params", {})
        KMeans = ModelRegistry.get(model_name)
        km = KMeans(**params)
        km.fit(X)
        logger.info(f"[Clustering] inertia={km.inertia_:.6f}, centers={km.cluster_centers_.shape}, "
                    f"counts={np.bincount(km.labels_)}")
        return

    # Supervised path
    df_tr, df_te = train_test_split_df(df, test_size=float(data_cfg.get("test_size", 0.2)), seed=seed)
    X_tr, y_tr, feature_cols = extract_xy(df_tr, data_cfg["target"])
    X_te, y_te, _ = extract_xy(df_te, data_cfg["target"], feature_cols=feature_cols)

    pipe_cfg = cfg.get("PREPROCESS", {}).get("steps", [])
    if pipe_cfg:
        pipe = Pipeline(steps=pipe_cfg)
        X_tr = pipe.fit_transform(X_tr)
        X_te = pipe.transform(X_te)
        logger.info(f"[Preprocess] Applied pipeline, train shape -> {X_tr.shape}")
    else:
        logger.info("[Preprocess] No pipeline specified; using raw features.")

    model_name = cfg["MODEL"]["name"]
    params = cfg["MODEL"].get("params", {})
    ModelCls = ModelRegistry.get(model_name)
    model = ModelCls(**params)
    model.fit(X_tr, y_tr)

    if task == "regression":
        preds = model.predict(X_te)
        _mse = mse(y_te, preds)
        _mae = mae(y_te, preds)
        _r2 = r2_score(y_te, preds)
        logger.info(f"\n[Eval Regression] MSE={_mse:.6f}  MAE={_mae:.6f}  R2={_r2:.6f}\n")
    else:
        preds = model.predict(X_te)
        _acc = accuracy_score(y_te, preds)
        _f1 = f1_macro(y_te, preds)
        logger.info(f"\n[Eval Classification] ACC={_acc:.6f}  F1-macro={_f1:.6f}\n")


if __name__ == "__main__":
    main()