"""Generic stub adapter for every catalog model without a real adapter yet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..catalog import get_model
from .base import Adapter, RunResult


class StubAdapter(Adapter):
    """Raises NotImplementedError with a pointer to the upstream repo to port."""

    def __init__(self, model_id: str):
        self.model_id = model_id

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        entry = get_model(self.model_id)
        upstream = entry.get("upstream_repo", "unknown")
        pip_install = entry.get("pip_install", "unknown")
        raise NotImplementedError(
            f"No adapter implemented yet for model_id={self.model_id!r} "
            f"({entry.get('name', '?')}).\n"
            f"TODO: port the upstream implementation and wire it up here.\n"
            f"  upstream_repo: {upstream}\n"
            f"  pip_install:   {pip_install}\n"
            f"See models/catalog.yaml for full licensing and modality details."
        )
