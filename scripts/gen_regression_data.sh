#!/usr/bin/env bash
set -euo pipefail
# Example: generate polynomial regression dataset
python -m scripts.gen_data \
  --task regression \
  --generator poly_regression \
  --params '{"n_samples":2000,"n_features":8,"poly_degree":3,"noise":0.4}' \
  --seed 42 \
  --output ./examples/regression.csv
