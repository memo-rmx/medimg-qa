"""common_license_audit: weight-license verification across the whole model catalog.

Reads every entry in ``models/catalog/*.yaml`` (no network access) and
classifies its *weight* license from the structured fields:

  - ``restricted``: ``non_commercial`` and/or ``gated`` flag. These models are
    **disabled by default**: :func:`ensure_model_allowed` refuses them unless
    the caller explicitly opts in (``allow_non_commercial`` / ``allow_gated``
    or the ``MEDIMG_ALLOW_NON_COMMERCIAL`` / ``MEDIMG_ALLOW_GATED`` env vars).
  - ``review``: ``custom`` terms, or weight terms still ``unknown``. Allowed,
    but the terms must be read before any commercial/clinical use.
  - ``permissive``: only ``none`` (OSI license, no extra restriction known).

Any entry may also set ``default_enabled: false`` (whatever its flags,
``custom`` included): it is then refused too unless its id is listed in
``enable_models`` / ``MEDIMG_ENABLE_MODELS`` (comma separated).
``default_enabled: true`` never lifts a ``non_commercial``/``gated`` block.

Independently, an entry is ``verified`` only if it records BOTH a source and
a ``license_verified`` date (ISO ``YYYY-MM-DD``, not in the future): a URL on
its own is not a verification. Sources are read from ``license_source``
(string or list) and/or ``license_sources`` (list); both are merged. The
audit also reports inconsistencies such as a ``none`` flag whose weight text
still says "unknown"/"verify"/"confirm" (a permissive claim without evidence).

This gate is part of the common contract (``qa/contract.py``): it is enforced
by ``modules.run_module`` and by the Kaggle runner, not just reported.
"""

from __future__ import annotations

import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

RESTRICTED_FLAGS = ("non_commercial", "gated")
#: Aviso para entradas con ``research_only: true`` (p. ej. pesos "for research purposes only").
CLINICAL_USE_WARNING = "no apto para uso clínico (research_only: solo investigación)"
_HEDGE_RE = re.compile(r"\b(unknown|verify|confirm|unverified|tentative)\b", re.IGNORECASE)
_TRUE = {"1", "true", "yes", "on"}


class LicenseError(PermissionError):
    """Raised when a model's weight license is restricted and not explicitly allowed."""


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
        issues.append("default_enabled: false - disabled until explicitly enabled")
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
        "enabled_by_default": default_enabled and not restricted,
        "research_only": research_only,
        "clinical_use_warning": CLINICAL_USE_WARNING if research_only else None,
        "issues": issues,
    }


def _env_true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def _env_list(name: str) -> set[str]:
    return {x.strip() for x in os.environ.get(name, "").split(",") if x.strip()}


def ensure_model_allowed(
    model_id: str,
    allow_non_commercial: bool | None = None,
    allow_gated: bool | None = None,
    enable_models: Iterable[str] | None = None,
    catalog_path: Path | str | None = None,
) -> dict[str, Any]:
    """Raise :class:`LicenseError` unless ``model_id`` may run.

    Refused by default: ``non_commercial`` (opt in with ``allow_non_commercial``
    / ``MEDIMG_ALLOW_NON_COMMERCIAL=1``), ``gated`` (``allow_gated`` /
    ``MEDIMG_ALLOW_GATED=1``) and any ``default_enabled: false`` entry (list its
    id in ``enable_models`` / ``MEDIMG_ENABLE_MODELS``). ``None`` means "read
    the env var". Returns the classification dict when allowed.
    """
    from ..catalog import get_model

    info = classify(get_model(model_id, catalog_path))
    if allow_non_commercial is None:
        allow_non_commercial = _env_true("MEDIMG_ALLOW_NON_COMMERCIAL")
    if allow_gated is None:
        allow_gated = _env_true("MEDIMG_ALLOW_GATED")
    enabled = set(enable_models) if enable_models is not None else _env_list("MEDIMG_ENABLE_MODELS")
    blocked = []
    if not info["default_enabled"] and model_id not in enabled:
        blocked.append(f"default_enabled: false (enable_models=[{model_id!r}] / MEDIMG_ENABLE_MODELS={model_id})")
    if "non_commercial" in info["license_flags"] and not allow_non_commercial:
        blocked.append("non_commercial (set allow_non_commercial=True / MEDIMG_ALLOW_NON_COMMERCIAL=1)")
    if "gated" in info["license_flags"] and not allow_gated:
        blocked.append("gated (accept the upstream terms, then allow_gated=True / MEDIMG_ALLOW_GATED=1)")
    if blocked:
        raise LicenseError(
            f"model {model_id!r} is blocked by default: "
            + "; ".join(blocked)
            + f". Sources: {', '.join(info['license_source']) or 'none recorded'}"
            + (f". Aviso: {CLINICAL_USE_WARNING}" if info["research_only"] else "")
        )
    return info


def ensure_module_allowed(module: dict[str, Any], **license_opts: Any) -> list[dict[str, Any]]:
    """Apply :func:`ensure_model_allowed` to every model a module entry depends on."""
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
        blocked = [d for d in deps if d in by_id and not by_id[d]["enabled_by_default"]]
        module_report.append(
            {
                "id": mod["id"],
                "models": deps,
                "blocked_models": blocked,
                "missing_models": missing,
                "enabled_by_default": not blocked,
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
