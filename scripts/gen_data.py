#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from loguru import logger

from mlfactory.generators import build_dataframe_from_generator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate random CSV data via pluggable generators."
    )
    p.add_argument("--task", required=True, choices=["classification", "regression"],
                   help="Choose which label name to write (classification: 'label', regression: 'y').")
    p.add_argument("--generator", required=True,
                   help="Generator name: blobs | bubbles | linear_regression | poly_regression")
    p.add_argument("--params", default="{}",
                   help='JSON string of generator params, e.g. \'{"n_samples":1500,"n_features":4}\'')
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True, help="Output CSV path, e.g. ./examples/classification.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        params: Dict[str, Any] = json.loads(args.params) if args.params else {}
    except json.JSONDecodeError as e:
        raise SystemExit(f"Invalid --params JSON: {e}")

    target_col = "label" if args.task == "classification" else "y"
    df: pd.DataFrame = build_dataframe_from_generator(
        name=args.generator,
        params=params,
        target_col=target_col,
        seed=int(args.seed),
    )

    # Ensure directory
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(f"[gen_data] Wrote {df.shape} to {out_path}")


if __name__ == "__main__":
    main()