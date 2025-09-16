import numpy as np
from mlfactory.core.registry import ModelRegistry

def test_decision_tree_classifier():
    rng = np.random.default_rng(0)
    Xp = rng.normal(1.0, 0.2, size=(120, 2))
    Xn = rng.normal(-1.0, 0.2, size=(120, 2))
    X = np.vstack([Xp, Xn])
    y = np.array([1]*120 + [0]*120)
    DTc = ModelRegistry.get("decision_tree_classifier")
    clf = DTc(max_depth=5).fit(X, y)
    acc = (clf.predict(X) == y).mean()
    assert acc > 0.95

def test_random_forest_regressor():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    w = rng.normal(size=(5,))
    y = X @ w + 0.2*rng.normal(size=400)
    RFr = ModelRegistry.get("random_forest_regressor")
    reg = RFr(n_estimators=50, max_depth=8).fit(X, y)
    mse = np.mean((reg.predict(X) - y) ** 2)
    assert mse < 0.5
