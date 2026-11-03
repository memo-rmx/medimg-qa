"""Loads the QA module registry (models/modules.yaml) and runs implemented modules."""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import yaml


class ModuleError(Exception):
    """Raised for missing/malformed module entries, or unsupported module calls."""


def _resolve_modules_path(path: Path | str | None) -> Path:
    if path is not None:
        return Path(path)
    env = os.environ.get("MEDIMG_MODULES_PATH")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "models" / "modules.yaml",  # repo src layout: src/medimg_kaggle/..
        here.parent.parent / "modules.yaml",  # bundled flat next to the package (Kaggle job)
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
    if not isinstance(data, dict) or "modules" not in data:
        raise ModuleError(f"{path} does not look like a modules file")
    return data


def load_modules(path: Path | str | None = None) -> dict[str, Any]:
    """Return the parsed modules dict (cached by resolved path)."""
    return _load_cached(str(_resolve_modules_path(path)))


def list_modules(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return all module entries."""
    return list(load_modules(path)["modules"])


def get_module(module_id: str, path: Path | str | None = None) -> dict[str, Any]:
    """Return one module entry by id, or raise ModuleError."""
    for entry in list_modules(path):
        if entry["id"] == module_id:
            return entry
    raise ModuleError(f"unknown module id: {module_id!r}")


def _run_tc_organ_volumes(study_path: Path, **opts: Any) -> dict[str, Any]:
    from .qa import organ_volumes

    return organ_volumes.run(study_path, **opts)


def _run_rx_chest(study_path: Path, **opts: Any) -> dict[str, Any]:
    from .adapters.torchxrayvision_adapter import RxChestAdapter

    study_path = Path(study_path)
    output_dir = Path(opts.pop("output_dir", None) or tempfile.mkdtemp(prefix="rx_chest_"))
    result = RxChestAdapter().run(study_path, output_dir, **opts)
    return {"output_path": str(result.output_path), **result.metadata}


def _run_common_technical_qa(study_path: Path, **opts: Any) -> dict[str, Any]:
    from .qa import technical_qa

    return technical_qa.run(study_path, order=opts.get("order"))


def _run_common_report_qa(study_path: Path, **opts: Any) -> dict[str, Any]:
    from .qa import report_qa

    study_path = Path(study_path)
    report_text = study_path.read_text(encoding="utf-8")
    return report_qa.run(
        report_text,
        order=opts.get("order"),
        conclusion_text=opts.get("conclusion_text"),
        llm_hook=opts.get("llm_hook"),
    )


def _rm(name: str) -> Callable[..., dict[str, Any]]:
    def _run(study_path: Path, **opts: Any) -> dict[str, Any]:
        from .qa import rm

        return getattr(rm, name)(study_path, **opts)

    return _run


#: Real implementations, keyed by module id. Every other id is a stub that
#: raises NotImplementedError with a pointer to candidate models.
_IMPLEMENTATIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "tc_organ_volumes": _run_tc_organ_volumes,
    "rx_chest": _run_rx_chest,
    "common_technical_qa": _run_common_technical_qa,
    "common_report_qa": _run_common_report_qa,
    "rm_synthseg_volumetry": _rm("run_synthseg_volumetry"),
    "rm_brain_tumor": _rm("run_brain_tumor"),
    "rm_prostate_pirads": _rm("run_prostate_pirads"),
    "rm_ms_lesions": _rm("run_ms_lesions"),
}


def run_module(module_id: str, study_path: Path | str, **opts: Any) -> dict[str, Any]:
    """Run a QA module by id.

    ``study_path`` is a NIfTI/DICOM path for image-based modules, or a text
    file path for ``common_report_qa``. Raises ModuleError for unknown ids,
    NotImplementedError for cataloged-but-unimplemented (stub) modules.
    """
    entry = get_module(module_id)  # raises ModuleError if unknown
    impl = _IMPLEMENTATIONS.get(module_id)
    if impl is None:
        models = entry.get("models") or []
        raise NotImplementedError(
            f"Module {module_id!r} ({entry.get('description', '?')}) has no "
            f"implementation yet (status={entry.get('status')}).\n"
            f"TODO: implement it using candidate models: {', '.join(models) if models else 'n/a'}\n"
            f"See models/modules.yaml and models/catalog/ for details."
        )
    return impl(Path(study_path), **opts)


def registered_implementations() -> list[str]:
    """Module ids with a real (non-stub) implementation."""
    return list(_IMPLEMENTATIONS)


__all__ = [
    "ModuleError",
    "load_modules",
    "list_modules",
    "get_module",
    "run_module",
    "registered_implementations",
]
