"""Implementaciones perezosas para los registros de modalidad (``qa/registry_<modalidad>.py``).

Una :class:`LazyImpl` importa el módulo pesado solo al ejecutarse, así que
importar ``medimg_kaggle.modules`` no carga torch, pydicom, etc.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any


class LazyImpl:
    """Callable ``(study_path, **opts) -> dict`` que delega en ``<module>.<attr>``."""

    def __init__(self, module: str, attr: str):
        self.module, self.attr = module, attr
        self.__name__ = f"lazy_{attr}"

    def __call__(self, study_path: Path, **opts: Any) -> dict[str, Any]:
        return getattr(importlib.import_module(self.module), self.attr)(study_path, **opts)

    def __repr__(self) -> str:
        return f"LazyImpl({self.module!r}, {self.attr!r})"


__all__ = ["LazyImpl"]
