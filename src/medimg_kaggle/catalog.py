"""Loads and queries the model catalog (models/catalog.yaml)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


class CatalogError(Exception):
    """Raised for missing or malformed catalog entries."""


def _resolve_catalog_path(path: Path | str | None) -> Path:
    if path is not None:
        return Path(path)
    env = os.environ.get("MEDIMG_CATALOG_PATH")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "models" / "catalog.yaml",  # repo src layout: src/medimg_kaggle/..
        here.parent.parent / "catalog.yaml",  # bundled flat next to the package (Kaggle job)
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


@lru_cache(maxsize=4)
def _load_cached(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "models" not in data:
        raise CatalogError(f"{path} does not look like a catalog file")
    return data


def load_catalog(path: Path | str | None = None) -> dict[str, Any]:
    """Return the parsed catalog dict (cached by resolved path)."""
    return _load_cached(str(_resolve_catalog_path(path)))


def list_models(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return all model entries."""
    return list(load_catalog(path)["models"])


def get_model(model_id: str, path: Path | str | None = None) -> dict[str, Any]:
    """Return one model entry by id, or raise CatalogError."""
    for entry in list_models(path):
        if entry["id"] == model_id:
            return entry
    raise CatalogError(f"unknown model id: {model_id!r}")


def mcp_tools(path: Path | str | None = None) -> list[str]:
    """Return the MedMLX MCP tool names listed in the catalog."""
    return list(load_catalog(path).get("medmlx_mcp_tools", []))
