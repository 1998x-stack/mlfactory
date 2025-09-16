"""Synthetic data generators (pluggable)."""
from .synthetic import GeneratorRegistry, build_dataframe_from_generator

__all__ = ["GeneratorRegistry", "build_dataframe_from_generator"]