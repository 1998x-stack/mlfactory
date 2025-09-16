import numpy as np

from mlfactory.core.registry import ModelRegistry


def test_svm_classifier_linear_separable():
    rng = np.random.default_rng(0)
    n = 400
    Xp = rng.normal(loc=1.0, scale=0.5, size=(n//2, 2))
    Xn = rng.normal(loc=-1.0, scale=0.5, size=(n//2, 2))
    X = np.vstack([Xp, Xn])
    y = np.array([1] * (n//2) + [0] * (n//2))
    SVM = ModelRegistry.get("svm_classifier")
    clf = SVM(l2=1.0, epochs=10, batch_size=64)
    clf.fit(X, y)
    preds = clf.predict(X)
    assert (preds == y).mean() > 0.95


def test_svm_regressor_basic():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    w = rng.normal(size=(3,))
    y = X @ w + rng.normal(scale=0.1, size=(300,))
    SVR = ModelRegistry.get("svm_regressor")
    reg = SVR(l2=1.0, C=1.0, epsilon=0.05, epochs=12, batch_size=64)
    reg.fit(X, y)
    mse = np.mean((reg.predict(X) - y) ** 2)
    assert mse < 0.1
