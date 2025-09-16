import numpy as np

from mlfactory.preprocess.pipeline import Pipeline


def test_pipeline_scalers_and_pca():
    X = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    pipe = Pipeline(steps=[
        {"name": "standard_scaler"},
        {"name": "pca", "params": {"n_components": 1}}
    ])
    Z = pipe.fit_transform(X)
    assert Z.shape == (3, 1)
    Z2 = pipe.transform(X)
    assert np.allclose(Z, Z2, atol=1e-6)


def test_poly_features_shape():
    X = np.random.randn(5, 3)
    pipe = Pipeline(steps=[
        {"name": "poly_features", "params": {"degree": 2, "include_bias": False}}
    ])
    Z = pipe.fit_transform(X)
    # features: degree 1 -> 3, degree 2 (with replacement) -> 6; total 9
    assert Z.shape == (5, 9)
