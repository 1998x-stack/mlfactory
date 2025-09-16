import numpy as np

from mlfactory.core.registry import ModelRegistry


def test_linear_regression_fit_predict():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    w_true = rng.normal(size=(5,))
    y = X @ w_true + 0.1 * rng.normal(size=(200,))
    LinReg = ModelRegistry.get("linear_regression")
    model = LinReg(fit_intercept=True, l2=0.0, solver="auto")
    model.fit(X, y)
    y_hat = model.predict(X)
    # Should be very close
    assert np.mean((y - y_hat) ** 2) < 0.05


def test_logistic_classifier_binary():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    w = rng.normal(size=(4,))
    logits = X @ w
    y = (logits > 0).astype(int)
    Logit = ModelRegistry.get("linear_classifier")
    clf = Logit(fit_intercept=True, l2=1.0)
    clf.fit(X, y)
    preds = clf.predict(X)
    acc = (preds == y).mean()
    assert acc > 0.9
