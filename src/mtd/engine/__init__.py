"""Training/prediction backends, selected by an experiment's `model.framework`."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

BACKENDS = {"ultralytics": "mtd.engine.ultralytics_backend", "rfdetr": "mtd.engine.rfdetr_backend"}


def get_backend(framework: str) -> ModuleType:
    try:
        return import_module(BACKENDS[framework])
    except KeyError:
        raise ValueError(f"unknown framework {framework!r}; one of {list(BACKENDS)}") from None
