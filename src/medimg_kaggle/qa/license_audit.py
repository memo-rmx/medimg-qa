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

Independently, an entry is ``verified`` only if it records a
``license_source`` (URL of the LICENSE / model card the terms were read
from). The audit reports unverified entries and inconsistencies such as a
``none`` flag whose weight text still says "unknown"/"verify"/"confirm"
(a permissive claim without evidence).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterable

RESTRICTED_FLAGS = ("non_commercial", "gated")
_HEDGE_RE = re.compile(r"\b(unknown|verify|confirm|unverified|tentative)\b", re.IGNORECASE)
_TRUE = {"1", "true", "yes", "on"}


class LicenseError(PermissionError):
    """Raised when a model's weight license is restricted and not explicitly allowed."""


def _sources(entry: dict[str, Any]) -> list[str]:
    src = entry.get("license_source")
    if not src:
        return []
    items = [src] if isinstance(src, str) else list(src)
    return [s for s in (str(x).strip() for x in items) if s.startswith(("http://", "https://"))]


def classify(entry: dict[str, Any]) -> dict[str, Any]:
    """Return the license classification for one catalog entry."""
    flags = list(entry.get("license_flags") or [])
    weights_text = str(entry.get("license_weights", "") or "")
    sources = _sources(entry)
    restricted = [f for f in flags if f in RESTRICTED_FLAGS]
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
        "license_verified": entry.get("license_verified"),
        "status": status,
        "verified": bool(sources),
        "enabled_by_default": not restricted,
        "issues": issues,
    }


def _env_true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def ensure_model_allowed(
    model_id: str,
    allow_non_commercial: bool | None = None,
    allow_gated: bool | None = None,
    catalog_path: Path | str | None = None,
) -> dict[str, Any]:
    """Raise :class:`LicenseError` if ``model_id`` is restricted and not opted in.

    ``None`` for an ``allow_*`` argument means "read the env var"
    (``MEDIMG_ALLOW_NON_COMMERCIAL`` / ``MEDIMG_ALLOW_GATED``); the default is
    to refuse. Returns the classification dict when allowed.
    """
    from ..catalog import get_model

    info = classify(get_model(model_id, catalog_path))
    if allow_non_commercial is None:
        allow_non_commercial = _env_true("MEDIMG_ALLOW_NON_COMMERCIAL")
    if allow_gated is None:
        allow_gated = _env_true("MEDIMG_ALLOW_GATED")
    blocked = []
    if "non_commercial" in info["license_flags"] and not allow_non_commercial:
        blocked.append("non_commercial (set allow_non_commercial=True / MEDIMG_ALLOW_NON_COMMERCIAL=1)")
    if "gated" in info["license_flags"] and not allow_gated:
        blocked.append("gated (accept the upstream terms, then allow_gated=True / MEDIMG_ALLOW_GATED=1)")
    if blocked:
        raise LicenseError(
            f"model {model_id!r} is disabled by default because its weight license is: "
            + "; ".join(blocked)
            + f". Sources: {', '.join(info['license_source']) or 'none recorded'}"
        )
    return info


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
        restricted = [d for d in deps if d in by_id and by_id[d]["status"] == "restricted"]
        module_report.append(
            {
                "id": mod["id"],
                "models": deps,
                "restricted_models": restricted,
                "missing_models": missing,
                "enabled_by_default": not restricted,
            }
        )

    summary = {
        "total": len(models),
        "verified": sum(m["verified"] for m in models),
        "unverified": sum(not m["verified"] for m in models),
        "permissive": sum(m["status"] == "permissive" for m in models),
        "review": sum(m["status"] == "review" for m in models),
        "restricted": sum(m["status"] == "restricted" for m in models),
    }
    issues = [f"{m['id']}: {i}" for m in models for i in m["issues"]]
    issues += [f"module {r['id']}: unknown catalog model(s) {r['missing_models']}" for r in module_report if r["missing_models"]]
    return {"summary": summary, "models": models, "modules": module_report, "issues": issues}


def run(catalog_path: Path | str | None = None) -> dict[str, Any]:
    """Module entry point (``common_license_audit``)."""
    return audit(catalog_path)


__all__ = ["LicenseError", "RESTRICTED_FLAGS", "classify", "ensure_model_allowed", "audit", "run"]
