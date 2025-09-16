# mlfactory

A lightweight, **pluggable** machine-learning project built from scratch on NumPy, SciPy, and pandas.
It provides a factory-based registry to assemble **models**, **data generators**, and **preprocess pipelines**
via YAML/CLI.

## Models
- `linear_regression`
- `linear_classifier` (logistic, OvR)
- `svm_classifier` (linear hinge loss, OvR)
- `svm_regressor` (linear epsilon-SVR in primal)
- `knn_classifier`, `knn_regressor`
- `kmeans`
- `decision_tree_classifier`, `decision_tree_regressor`
- `bagging_classifier`, `bagging_regressor`
- `random_forest_classifier`, `random_forest_regressor`

## Synthetic Generators (plug-ins)
- `blobs` (multi-class Gaussian blobs)
- `bubbles` (concentric-ring classification, “bubble” classes)
- `linear_regression` (y = Xw + noise)
- `poly_regression` (polynomial target + noise)

## Preprocess Pipeline (plug-ins)
- `standard_scaler`, `minmax_scaler`, `robust_scaler`
- `pca` (SVD)
- `poly_features` (PolynomialFeatures)

## Quickstart
```bash
pip install -r requirements.txt

# Train regression (uses a generator + preprocess)
python -m mlfactory.cli --cfg configs/regression.yaml

# Train classification (uses a generator + preprocess)
python -m mlfactory.cli --cfg configs/classification.yaml
```
