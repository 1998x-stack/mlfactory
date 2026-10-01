import numpy as np
from mlfactory.core.registry import ModelRegistry

def _standardize(X):
    X = X.astype(float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (X - mu) / sd

def _make_regression_data(seed=0, n_samples=1500, n_features=8, noise=0.1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    w = rng.normal(size=(n_features,))
    y = X @ w + rng.normal(scale=noise, size=n_samples)
    X = _standardize(X)
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]

def _split(X, y, test_ratio=0.25, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    cut = int(n * (1 - test_ratio))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]

def _mse(model_name, **params):
    X, y = _make_regression_data()
    Xtr, Xte, ytr, yte = _split(X, y)
    Reg = ModelRegistry.get(model_name)
    reg = Reg(**params).fit(Xtr, ytr)
    preds = reg.predict(Xte)
    return float(np.mean((preds - yte) ** 2))

def test_linear_regression():
    assert _mse("linear_regression", l2=0.0, solver="auto") < 0.05

def test_svm_regressor():
    assert _mse("svm_regressor", l2=1.0, C=1.0, epsilon=0.05, epochs=15, batch_size=64) < 0.3

def test_knn_regressor():
    assert _mse("knn_regressor", n_neighbors=7, weights="distance") < 0.2

def test_decision_tree_regressor():
    assert _mse("decision_tree_regressor", max_depth=10, min_samples_split=2) < 0.2

def test_bagging_regressor():
    assert _mse("bagging_regressor", n_estimators=60, max_depth=8, min_samples_split=2) < 0.15

def test_random_forest_regressor():
    assert _mse("random_forest_regressor", n_estimators=100, max_depth=12, min_samples_split=2, max_features=0.7) < 0.12
