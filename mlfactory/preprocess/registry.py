from __future__ import annotations

from typing import Dict, Type

from mlfactory.preprocess.base import BaseTransformer


class PreprocessRegistry:
    """Registry for preprocess transformers."""
    _REG: Dict[str, Type[BaseTransformer]] = {}

    @classmethod
    def register(cls, name: str):
        def _decorator(tcls: Type[BaseTransformer]):
            cls._REG[name] = tcls
            return tcls
        return _decorator

    @classmethod
    def get(cls, name: str) -> Type[BaseTransformer]:
        if name not in cls._REG:
            raise KeyError(f"Transformer '{name}' not found. Registered: {list(cls._REG)}")
        return cls._REG[name]
