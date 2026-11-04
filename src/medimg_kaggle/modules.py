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

    return technical_qa.run(study_path, order=opts.get("order"), max_files=opts.get("max_files"))


def _run_common_prior_comparison(study_path: Path, **opts: Any) -> dict[str, Any]:
    from .qa import prior_comparison

    thresholds = {k: v for k, v in opts.items() if k in prior_comparison.DEFAULTS}
    return prior_comparison.run(study_path, prior=opts.get("prior"), **thresholds)


def _run_common_license_audit(study_path: Path | None = None, **opts: Any) -> dict[str, Any]:
    """Audit the whole catalog; ``study_path`` may point to a catalog dir (else the default)."""
    from .qa import license_audit

    catalog = opts.get("catalog_path")
    if catalog is None and study_path is not None and Path(study_path).exists():
        catalog = study_path
    return license_audit.run(catalog)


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


#: Real implementations, keyed by module id. Every other id is a stub that
#: raises NotImplementedError with a pointer to candidate models.
_IMPLEMENTATIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "tc_organ_volumes": _run_tc_organ_volumes,
    "rx_chest": _run_rx_chest,
    "common_technical_qa": _run_common_technical_qa,
    "common_report_qa": _run_common_report_qa,
    "common_prior_comparison": _run_common_prior_comparison,
    "common_license_audit": _run_common_license_audit,
}


#: Registros de modalidad: cada archivo ``medimg_kaggle/qa/registry_<modalidad>.py``
#: exporta ``IMPLEMENTATIONS`` (dict id -> callable). Se descubren solos, así que
#: cada rama de modalidad solo añade su propio archivo y combinar ramas nunca
#: toca líneas compartidas de este archivo (antes, dos fábricas casi idénticas
#: añadidas en el mismo sitio se fusionaban mal y se perdía un ``return _run``).
_BASE_IMPLEMENTATIONS = frozenset(_IMPLEMENTATIONS)


def _modality_implementations() -> dict[str, Callable[..., dict[str, Any]]]:
    import importlib
    import pkgutil

    from . import qa

    found: dict[str, Callable[..., dict[str, Any]]] = {}
    for info in sorted(pkgutil.iter_modules(qa.__path__), key=lambda i: i.name):
        if not info.name.startswith("registry_"):
            continue
        impls = getattr(importlib.import_module(f"{qa.__name__}.{info.name}"), "IMPLEMENTATIONS", None)
        if not isinstance(impls, dict):
            raise ModuleError(f"qa/{info.name}.py must export an IMPLEMENTATIONS dict")
        for module_id, impl in impls.items():
            if module_id in _BASE_IMPLEMENTATIONS or module_id in found:
                raise ModuleError(f"module {module_id!r} registered twice (qa/{info.name}.py)")
            if not callable(impl):
                raise ModuleError(f"module {module_id!r} in qa/{info.name}.py is not callable")
            found[module_id] = impl
    return found


_IMPLEMENTATIONS.update(_modality_implementations())


#: Keyword options consumed by the license gate (never forwarded to modules).
LICENSE_OPT_KEYS = ("allow_non_commercial", "allow_gated", "enable_models")


def run_module(module_id: str, study_path: Path | str, **opts: Any) -> dict[str, Any]:
    """Run a QA module by id.

    ``study_path`` is a NIfTI/DICOM path for image-based modules, or a text
    file path for ``common_report_qa``. Raises ModuleError for unknown ids,
    NotImplementedError for cataloged-but-unimplemented (stub) modules and
    nunca bloquea por licencia (``qa.license_audit`` es solo informativo).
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
    # Licencias: solo registro informativo (decisión del responsable,
    # 2026-11-04). Nada se bloquea; las antiguas opciones de opt-in
    # (allow_non_commercial / allow_gated / enable_models) se aceptan y se ignoran.
    from .qa.license_audit import ensure_module_allowed

    for key in LICENSE_OPT_KEYS:
        opts.pop(key, None)
    if license_gate_mode(entry) == "upfront":
        ensure_module_allowed(entry)  # registra avisos en el log; nunca lanza
    return impl(Path(study_path), **opts)


def license_gate_mode(entry: dict[str, Any]) -> str:
    """``"upfront"`` (por defecto) u ``"on_use"``: dónde se registran los avisos de licencia (informativo)."""
    mode = str(entry.get("license_gate") or "upfront").strip().lower()
    if mode not in {"upfront", "on_use"}:
        raise ModuleError(f"module {entry.get('id')!r}: unknown license_gate {mode!r} (upfront | on_use)")
    return mode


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
    "LICENSE_OPT_KEYS",
    "license_gate_mode",
]
