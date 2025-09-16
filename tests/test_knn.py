import numpy as np
from mlfactory.core.registry import ModelRegistry

def test_knn_classifier_simple():
    X = np.array([[0,0],[0,1],[1,0],[5,5],[5,6],[6,5]], dtype=float)
    y = np.array([0,0,0,1,1,1], dtype=int)
    KNNc = ModelRegistry.get("knn_classifier")
    clf = KNNc(n_neighbors=3).fit(X, y)
    preds = clf.predict(np.array([[0.1,0.2],[5.5,5.2]]))
    assert (preds == np.array([0,1])).all()

def test_knn_regressor_simple():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    w = np.array([1.0, -2.0, 0.5])
    y = X @ w + rng.normal(0, 0.05, size=100)
    KNNr = ModelRegistry.get("knn_regressor")
    reg = KNNr(n_neighbors=5).fit(X, y)
    mse = np.mean((reg.predict(X) - y) ** 2)
    assert mse < 0.2
