"""Pluggable preprocessing pipeline (factory-mode)."""
from .pipeline import Pipeline
from .registry import PreprocessRegistry

__all__ = ["Pipeline", "PreprocessRegistry"]
