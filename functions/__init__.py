"""Expose the original helper modules without importing plotting packages for CLI jobs."""
from importlib import import_module

__all__ = ["helper", "lib"]


def __getattr__(name):
    if name in __all__:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(name)
