import numpy as np
from mlfactory.core.registry import ModelRegistry

def test_kmeans_basic():
    rng = np.random.default_rng(0)
    X1 = rng.normal(loc=-2.0, scale=0.3, size=(100, 2))
    X2 = rng.normal(loc=+2.0, scale=0.3, size=(100, 2))
    X = np.vstack([X1, X2])
    KMeans = ModelRegistry.get("kmeans")
    km = KMeans(n_clusters=2, n_init=3, max_iter=100).fit(X)
    assert km.cluster_centers_.shape == (2, 2)
    assert km.labels_.shape == (200,)
    assert km.inertia_ > 0
