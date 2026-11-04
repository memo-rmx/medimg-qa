"""Registro de módulos TC (descubierto por ``modules._modality_implementations``).

Las implementaciones viven en ``qa/tc/`` (dependencias pesadas importadas allí de forma perezosa).
"""

from __future__ import annotations

from .tc import TC_IMPLEMENTATIONS as IMPLEMENTATIONS

__all__ = ["IMPLEMENTATIONS"]
