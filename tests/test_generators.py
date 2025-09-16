import numpy as np

from mlfactory.generators import build_dataframe_from_generator


def test_blobs_dataframe():
    df = build_dataframe_from_generator(
        name="blobs",
        params=dict(n_samples=300, n_features=3, n_classes=4, cluster_std=0.7),
        target_col="label",
        seed=0,
    )
    assert "label" in df.columns
    assert df.shape == (300, 4)  # 3 features + 1 target
    assert df["label"].nunique() == 4


def test_bubbles_dataframe():
    df = build_dataframe_from_generator(
        name="bubbles",
        params=dict(n_samples=300, n_features=2, n_classes=3, radii=[0.8, 1.5, 2.2], noise=0.05),
        target_col="label",
        seed=0,
    )
    assert df.shape[1] == 3
    assert set(df["label"].unique()) <= {0, 1, 2}


def test_poly_regression_dataframe():
    df = build_dataframe_from_generator(
        name="poly_regression",
        params=dict(n_samples=200, n_features=4, poly_degree=3, noise=0.2),
        target_col="y",
        seed=0,
    )
    assert df.shape == (200, 5)
