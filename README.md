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


## What’s new
- **StratifiedKFold** utilities (`mlfactory.core.cv`) and `cross_val_score(...)`.
- **Random Forest feature importances**: `model.feature_importances_` (mean impurity decrease).
- **OOB early stopping** for `bagging_*` and `random_forest_*`:
  - Params: `oob_early_stop` (bool), `oob_eval_every`, `oob_patience`, `oob_min_delta`
  - Attributes: `n_estimators_fitted_`, `oob_score_` (cls), `oob_mse_` (reg), `oob_history_`.
- **Clustering metrics** in `mlfactory.core.metrics`:
  - `silhouette_score(X, labels)`
  - `nmi_score(y_true, labels_pred)`


## CLI (clustering)
If your dataset contains a ground-truth target column, the CLI will print **Silhouette** and **NMI**:
```yaml
TASK: clustering
DATA:
  source: generator
  target: "label"     # optional; if present, NMI is reported
  generator:
    name: blobs
    params: { n_samples: 900, n_features: 4, n_classes: 3 }
```
