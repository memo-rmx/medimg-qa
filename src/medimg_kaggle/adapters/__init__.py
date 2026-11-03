"""Adapters: one per cataloged model, implementing the upstream runner."""

from __future__ import annotations

from ..catalog import list_models
from .base import Adapter, RunResult
from .stubs import StubAdapter
from .totalsegmentator import TotalSegmentatorAdapter
from .torchxrayvision_adapter import RxChestAdapter
from .mg_density_adapter import MgDensityAdapter
from .mg_mass_calc_adapter import MgMassCalcAdapter

#: Explicit real adapters, keyed by catalog model id. Every other id falls
#: back to StubAdapter.
_REAL_ADAPTERS: dict[str, type[Adapter]] = {
    "totalsegmentator": TotalSegmentatorAdapter,
    "torchxrayvision": RxChestAdapter,
    "mg_density_model": MgDensityAdapter,
    "mg_mass_calc_model": MgMassCalcAdapter,
}


def get_adapter(model_id: str) -> Adapter:
    """Return the adapter instance for a catalog model id.

    Validates the id against the catalog first so unknown ids fail fast with
    a clear CatalogError instead of silently returning a stub.
    """
    # Raises CatalogError if model_id is unknown.
    from ..catalog import get_model

    get_model(model_id)

    adapter_cls = _REAL_ADAPTERS.get(model_id)
    if adapter_cls is not None:
        return adapter_cls()
    return StubAdapter(model_id)


def registered_real_adapters() -> list[str]:
    """Model ids with a real (non-stub) adapter implemented."""
    return list(_REAL_ADAPTERS)


__all__ = [
    "Adapter",
    "RunResult",
    "StubAdapter",
    "TotalSegmentatorAdapter",
    "RxChestAdapter",
    "MgDensityAdapter",
    "MgMassCalcAdapter",
    "get_adapter",
    "registered_real_adapters",
    "list_models",
]
