import numpy as np
from mlfactory.core.registry import ModelRegistry

def test_kmeans_basic_convergence():
    rng = np.random.default_rng(0)
    X1 = rng.normal(loc=-2.0, scale=0.3, size=(150, 3))
    X2 = rng.normal(loc=+2.0, scale=0.3, size=(150, 3))
    X3 = rng.normal(loc=+2.0, scale=0.3, size=(150, 3))
    X3[:, 0] -= 3.5  # separate third cluster
    X = np.vstack([X1, X2, X3])
    KMeans = ModelRegistry.get("kmeans")
    km = KMeans(n_clusters=3, n_init=4, max_iter=200, tol=1e-4, seed=0).fit(X)
    assert km.cluster_centers_.shape == (3, 3)
    assert km.labels_.shape == (450,)
    assert km.inertia_ > 0
    # predicting should return 3 labels
    pred_labels = km.predict(X[:10])
    assert pred_labels.shape == (10,)
