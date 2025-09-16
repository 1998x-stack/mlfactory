import numpy as np

from mlfactory.core.registry import ModelRegistry


def test_registry_has_models():
    for name in ["linear_regression", "linear_classifier", "svm_classifier", "svm_regressor"]:
        cls = ModelRegistry.get(name)
        assert cls is not None
