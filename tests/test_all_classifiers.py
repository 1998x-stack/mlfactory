import numpy as np
from mlfactory.core.registry import ModelRegistry

def _standardize(X):
    X = X.astype(float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (X - mu) / sd

def _make_classification_data(seed=0, n_samples=1200, n_features=6, n_classes=3, cluster_std=0.7):
    rng = np.random.default_rng(seed)
    # Build well-separated blobs (linearly friendly)
    centers = rng.uniform(-3.5, 3.5, size=(n_classes, n_features))
    counts = np.full(n_classes, n_samples // n_classes, dtype=int)
    counts[: n_samples % n_classes] += 1
    X = []
    y = []
    for c, cnt in enumerate(counts):
        Xc = rng.normal(loc=centers[c], scale=cluster_std, size=(cnt, n_features))
        X.append(Xc)
        y.append(np.full(cnt, c))
    X = np.vstack(X); y = np.concatenate(y)
    X = _standardize(X)
    # shuffle
    idx = rng.permutation(X.shape[0])
    return X[idx], y[idx]

def _split(X, y, test_ratio=0.25, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    cut = int(n * (1 - test_ratio))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]

def _acc(model_name, **params):
    X, y = _make_classification_data()
    Xtr, Xte, ytr, yte = _split(X, y)
    Cls = ModelRegistry.get(model_name)
    clf = Cls(**params).fit(Xtr, ytr)
    preds = clf.predict(Xte)
    return (preds == yte).mean()

def test_logistic_ovr():
    assert _acc("linear_classifier", l2=1.0, max_iter=500) > 0.88

def test_svm_classifier():
    assert _acc("svm_classifier", l2=0.8, epochs=12, batch_size=64) > 0.9

def test_knn_classifier():
    assert _acc("knn_classifier", n_neighbors=5, weights="distance") > 0.9

def test_decision_tree_classifier():
    assert _acc("decision_tree_classifier", max_depth=10, min_samples_split=2) > 0.95

def test_bagging_classifier():
    assert _acc("bagging_classifier", n_estimators=60, max_depth=8, min_samples_split=2) > 0.96

def test_random_forest_classifier():
    assert _acc("random_forest_classifier", n_estimators=80, max_depth=10, min_samples_split=2, max_features="sqrt") > 0.97
