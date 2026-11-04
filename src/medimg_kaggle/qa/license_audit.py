"""common_license_audit: registro INFORMATIVO de licencias de pesos de todo el catálogo.

Por decisión del responsable (2026-11-04) **ninguna licencia bloquea la
ejecución**: todos los modelos quedan habilitados por defecto, sin
``MEDIMG_ENABLE_MODELS`` ni ``MEDIMG_ALLOW_NON_COMMERCIAL`` / ``MEDIMG_ALLOW_GATED``.
Este módulo solo registra lo que dice el catálogo (``models/catalog/*.yaml``,
sin red) para que el usuario sepa bajo qué términos usa cada modelo:

  - ``restricted``: flag ``non_commercial`` y/o ``gated``.
  - ``review``: términos ``custom`` o todavía ``unknown``.
  - ``permissive``: solo ``none`` (licencia OSI sin restricción conocida).

``default_enabled: false`` y ``research_only: true`` del catálogo también se
registran (``license_notices``; ``research_only`` añade el aviso "no apto para
uso clínico"), pero no deshabilitan nada.

``verified`` es verdadero solo si la entrada tiene una fuente
(``license_source`` y/o ``license_sources``) y una fecha ``license_verified``
(``YYYY-MM-DD``, no futura). La auditoría también señala incoherencias, como un
flag ``none`` cuyo texto de pesos dice "unknown"/"verify"/"confirm".

:func:`ensure_model_allowed` / :func:`ensure_module_allowed` se conservan por
compatibilidad (los llaman ``modules.run_module``, el runner de Kaggle y los
módulos): **nunca lanzan**; devuelven la clasificación con ``license_notices``
y registran un aviso en el log. Las opciones ``allow_non_commercial``,
``allow_gated`` y ``enable_models`` se aceptan y se ignoran.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

RESTRICTED_FLAGS = ("non_commercial", "gated")
#: Aviso para entradas con ``research_only: true`` (p. ej. pesos "for research purposes only").
CLINICAL_USE_WARNING = "no apto para uso clínico (research_only: solo investigación)"
_HEDGE_RE = re.compile(r"\b(unknown|verify|confirm|unverified|tentative)\b", re.IGNORECASE)


_LOG = logging.getLogger(__name__)


class LicenseError(PermissionError):
    """Conservada por compatibilidad: el gate de licencias ya no la lanza (registro informativo)."""


def _sources(entry: dict[str, Any]) -> list[str]:
    """Merge ``license_source`` (str or list) and ``license_sources`` (list), keeping http(s) URLs."""
    items: list[Any] = []
    for key in ("license_source", "license_sources"):
        src = entry.get(key)
        if not src:
            continue
        items.extend([src] if isinstance(src, str) else list(src))
    out: list[str] = []
    for x in items:
        u = str(x).strip()
        if u.startswith(("http://", "https://")) and u not in out:
            out.append(u)
    return out


def _verified_date(value: Any) -> date | None:
    """Parse ``license_verified`` (YAML date or ISO string); None if absent/invalid/future."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        d = value.date()
    elif isinstance(value, date):
        d = value
    else:
        try:
            d = datetime.strptime(str(value).strip(), "%Y-%m-%d").date()
        except ValueError:
            return None
    return d if d <= date.today() else None


def _default_enabled(entry: dict[str, Any]) -> bool:
    value = entry.get("default_enabled", True)
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "no", "0", "off"}
    return bool(value)


def classify(entry: dict[str, Any]) -> dict[str, Any]:
    """Return the license classification for one catalog entry."""
    flags = list(entry.get("license_flags") or [])
    weights_text = str(entry.get("license_weights", "") or "")
    sources = _sources(entry)
    verified_on = _verified_date(entry.get("license_verified"))
    verified = bool(sources) and verified_on is not None
    default_enabled = _default_enabled(entry)
    restricted = [f for f in flags if f in RESTRICTED_FLAGS]
    research_only = _default_enabled({"default_enabled": entry.get("research_only", False)})
    unknown_terms = weights_text.strip().lower().startswith("unknown")

    if restricted:
        status = "restricted"
    elif "custom" in flags or unknown_terms or not flags:
        status = "review"
    else:
        status = "permissive"

    issues: list[str] = []
    if not sources:
        issues.append("no license_source URL: weight license not verified against a model card/LICENSE")
    elif verified_on is None:
        issues.append("license_source present but license_verified (YYYY-MM-DD, not in the future) missing/invalid: not verified")
    if not default_enabled:
        issues.append("default_enabled: false en el catálogo (informativo: no deshabilita el modelo)")
    if research_only:
        issues.append(CLINICAL_USE_WARNING)
    if not flags:
        issues.append("license_flags is empty")
    if "none" in flags and len(flags) > 1:
        issues.append(f"'none' combined with other flags {flags}")
    if flags == ["none"] and _HEDGE_RE.search(weights_text):
        issues.append("flagged permissive ('none') but license_weights is hedged (unknown/verify/confirm)")
    if unknown_terms and not restricted:
        issues.append("weight terms unknown")

    return {
        "id": entry.get("id"),
        "name": entry.get("name"),
        "license_flags": flags,
        "license_weights": weights_text,
        "license_source": sources,
        "license_verified": verified_on.isoformat() if verified_on else None,
        "status": status,
        "verified": verified,
        "default_enabled": default_enabled,
        "enabled_by_default": True,  # ninguna licencia bloquea (registro informativo)
        "license_notices": _notices(restricted, default_enabled, research_only),
        "research_only": research_only,
        "clinical_use_warning": CLINICAL_USE_WARNING if research_only else None,
        "issues": issues,
    }


def _notices(restricted: list[str], default_enabled: bool, research_only: bool) -> list[str]:
    notes = []
    if "non_commercial" in restricted:
        notes.append("non_commercial: términos de uso no comercial (informativo)")
    if "gated" in restricted:
        notes.append("gated: términos upstream a aceptar (informativo)")
    if not default_enabled:
        notes.append("default_enabled: false en el catálogo (informativo)")
    if research_only:
        notes.append(CLINICAL_USE_WARNING)
    return notes


def ensure_model_allowed(
    model_id: str,
    allow_non_commercial: bool | None = None,
    allow_gated: bool | None = None,
    enable_models: Iterable[str] | None = None,
    catalog_path: Path | str | None = None,
) -> dict[str, Any]:
    """Registra los términos de licencia de ``model_id``; **nunca bloquea**.

    Devuelve la clasificación (:func:`classify`) con ``license_notices``. Las
    opciones ``allow_*`` / ``enable_models`` (y sus variables de entorno) se
    aceptan por compatibilidad y no tienen efecto. Un id que no está en el
    catálogo devuelve un registro mínimo en vez de fallar.
    """
    from ..catalog import get_model

    try:
        info = classify(get_model(model_id, catalog_path))
    except Exception:  # noqa: BLE001 - informativo: nunca hace fallar la ejecución
        return {"id": model_id, "status": "unknown", "enabled_by_default": True,
                "license_notices": ["modelo no registrado en el catálogo (informativo)"]}
    if info["license_notices"]:
        _LOG.warning("licencia de %s (informativo, no bloquea): %s", model_id, "; ".join(info["license_notices"]))
    return info


def ensure_module_allowed(module: dict[str, Any], **license_opts: Any) -> list[dict[str, Any]]:
    """:func:`ensure_model_allowed` (informativo, nunca bloquea) para cada modelo del módulo."""
    return [ensure_model_allowed(m, **license_opts) for m in (module.get("models") or [])]


def audit(
    catalog_path: Path | str | None = None,
    modules: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit every catalog entry; also flag modules that depend on restricted models."""
    from ..catalog import list_models

    models = [classify(e) for e in list_models(catalog_path)]
    by_id = {m["id"]: m for m in models}

    if modules is None:
        from ..modules import list_modules

        modules = list_modules()
    module_report = []
    for mod in modules:
        deps = list(mod.get("models") or [])
        missing = [d for d in deps if d not in by_id]
        restricted = [d for d in deps if d in by_id and by_id[d]["license_notices"]]
        module_report.append(
            {
                "id": mod["id"],
                "models": deps,
                "blocked_models": [],  # ninguna licencia bloquea
                "restricted_models": restricted,  # modelos con avisos de licencia (informativo)
                "missing_models": missing,
                "enabled_by_default": True,
            }
        )

    summary = {
        "total": len(models),
        "verified": sum(m["verified"] for m in models),
        "unverified": sum(not m["verified"] for m in models),
        "permissive": sum(m["status"] == "permissive" for m in models),
        "review": sum(m["status"] == "review" for m in models),
        "restricted": sum(m["status"] == "restricted" for m in models),
        "research_only": sum(m["research_only"] for m in models),
    }
    issues = [f"{m['id']}: {i}" for m in models for i in m["issues"]]
    issues += [f"module {r['id']}: unknown catalog model(s) {r['missing_models']}" for r in module_report if r["missing_models"]]
    return {"summary": summary, "models": models, "modules": module_report, "issues": issues}


def run(catalog_path: Path | str | None = None) -> dict[str, Any]:
    """Module entry point (``common_license_audit``)."""
    return audit(catalog_path)


__all__ = ["LicenseError", "RESTRICTED_FLAGS", "CLINICAL_USE_WARNING", "classify", "ensure_model_allowed", "ensure_module_allowed", "audit", "run"]
