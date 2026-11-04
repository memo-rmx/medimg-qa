"""Registro de módulos RX P2 (descubierto por ``modules._modality_implementations``).

Las implementaciones viven en ``qa/rx_modules.py`` (dependencias pesadas importadas allí de forma perezosa).
"""

from __future__ import annotations

from .rx_modules import RX_IMPLEMENTATIONS as IMPLEMENTATIONS

__all__ = ["IMPLEMENTATIONS"]
