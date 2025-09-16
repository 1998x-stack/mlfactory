from __future__ import annotations

from typing import Callable, Dict, Type

from loguru import logger

from mlfactory.core.base import BaseModel


class ModelRegistry:
    """Simple name → class registry for plug-and-play models."""

    _REG: Dict[str, Type[BaseModel]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseModel]], Type[BaseModel]]:
        """Decorator to register a model class under a string name.

        中文说明：使用装饰器 `@ModelRegistry.register("name")` 即可将模型注入工厂。
        """
        def _decorator(model_cls: Type[BaseModel]) -> Type[BaseModel]:
            if name in cls._REG:
                logger.warning(f"[ModelRegistry] Overwriting model name: {name}")
            cls._REG[name] = model_cls
            return model_cls

        return _decorator

    @classmethod
    def get(cls, name: str) -> Type[BaseModel]:
        if name not in cls._REG:
            raise KeyError(f"Model '{name}' not found. Registered: {list(cls._REG)}")
        return cls._REG[name]
