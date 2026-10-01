#!/usr/bin/env bash
set -euo pipefail
# Example: generate multi-class "blobs" dataset
python -m scripts.gen_data \
  --task classification \
  --generator blobs \
  --params '{"n_samples":1500,"n_features":6,"n_classes":4,"cluster_std":1.0}' \
  --seed 42 \
  --output ./examples/classification.csv
