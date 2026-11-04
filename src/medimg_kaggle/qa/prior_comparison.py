"""common_prior_comparison: generic current-vs-prior study comparison.

Modality-agnostic helper: it does not run any model. It compares two
*structured* study results (the output of another module, or findings
entered by hand) and classifies every finding as ``new``, ``resolved``,
``increased``, ``decreased`` or ``stable``, plus per-measurement deltas.
Modality modules (e.g. TC lung nodules, MG prior comparison) can call
:func:`compare` directly with their own findings.

Study format (dict, or a path to a JSON file holding it)::

    {
      "identity": {"patient_pseudo_id": "pt-..", "study_pseudo_id": "st-.."},  # contract, see qa/contract.py
      "study_date": "2025-01-31",          # optional, ISO date or DICOM YYYYMMDD
      "modality": "CT", "body_part": "CHEST",  # optional, checked for consistency
      "findings": [                        # optional
        {"id": "n1", "label": "nodule", "location": "LSD",
         "size_mm": 6.0, "volume_mm3": 113.0, "centroid_mm": [x, y, z]}
      ],
      "measurements": {"liver_cm3": 1500.0}  # optional, name -> number
    }

Identity contract (:mod:`medimg_kaggle.qa.contract`): both studies must
carry ``identity.patient_pseudo_id`` (equal) and ``identity.study_pseudo_id``
(different); otherwise - a missing id on either side, different patients, a
prior that is the same study, or ids shaped like raw DICOM UIDs (not
pseudonymized) - the comparison is rejected with ``IdentityError``. A
successful comparison always reports ``identity.status == "verified"``.

Finding ids are never exported in clear: the result carries
``contract.pseudonymize(id, "fd")`` (same key rules as the rest
of the contract). Findings are matched by ``id`` first, then by ``label`` + ``location``, then
(when both have ``centroid_mm``) by nearest centroid of the same label within
``match_distance_mm``. Size change uses ``size_mm`` (relative threshold
``size_rel_threshold`` AND absolute ``size_abs_threshold_mm``, RECIST-like
defaults 20 % / 2 mm) or, if no size, ``volume_*`` (``volume_rel_threshold``,
default 25 %). Volume doubling time is reported when both volumes and both
dates are known and the finding grew.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .contract import IdentityError, check_same_subject, pseudonymize

DEFAULTS = {
    "size_rel_threshold": 0.20,
    "size_abs_threshold_mm": 2.0,
    "volume_rel_threshold": 0.25,
    "measurement_rel_threshold": 0.10,
    "match_distance_mm": 15.0,
}


def load_study(study: dict[str, Any] | Path | str) -> dict[str, Any]:
    """Return a study dict from a dict or a JSON file path."""
    if isinstance(study, dict):
        return study
    path = Path(study)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a JSON object describing one study")
    return data


def _finding_id(value: Any) -> str | None:
    """Finding ids come from the input: export only their pseudonym ``fd-<hmac>`` (None stays None)."""
    return pseudonymize(value, "fd")


def _parse_date(value: Any) -> date | None:
    if not value:
        return None
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(text[:10] if fmt == "%Y-%m-%d" else text[:8], fmt).date()
        except ValueError:
            continue
    return None


def _volume(f: dict[str, Any]) -> float | None:
    if f.get("volume_mm3") is not None:
        return float(f["volume_mm3"])
    if f.get("volume_cm3") is not None:
        return float(f["volume_cm3"]) * 1000.0
    return None


def _norm(value: Any) -> str:
    return str(value or "").strip().lower()


def _distance(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    ca, cb = a.get("centroid_mm"), b.get("centroid_mm")
    if not ca or not cb or len(ca) != len(cb):
        return None
    return math.dist([float(x) for x in ca], [float(x) for x in cb])


def _match(current: list[dict[str, Any]], prior: list[dict[str, Any]], max_dist: float):
    pairs: list[tuple[int, int, str]] = []
    free_c = set(range(len(current)))
    free_p = set(range(len(prior)))

    def take(ci: int, pi: int, how: str) -> None:
        pairs.append((ci, pi, how))
        free_c.discard(ci)
        free_p.discard(pi)

    # 1) explicit id
    prior_ids = {_norm(p.get("id")): i for i, p in enumerate(prior) if p.get("id") is not None}
    for ci, c in enumerate(current):
        pi = prior_ids.get(_norm(c.get("id"))) if c.get("id") is not None else None
        if pi is not None and pi in free_p:
            take(ci, pi, "id")
    # 2) label + location
    for ci in sorted(free_c):
        c = current[ci]
        if not c.get("location"):
            continue
        for pi in sorted(free_p):
            p = prior[pi]
            if _norm(p.get("label")) == _norm(c.get("label")) and _norm(p.get("location")) == _norm(c.get("location")):
                take(ci, pi, "label+location")
                break
    # 3) nearest centroid with the same label (greedy, closest pairs first)
    cands = []
    for ci in free_c:
        for pi in free_p:
            if _norm(current[ci].get("label")) != _norm(prior[pi].get("label")):
                continue
            d = _distance(current[ci], prior[pi])
            if d is not None and d <= max_dist:
                cands.append((d, ci, pi))
    for d, ci, pi in sorted(cands):
        if ci in free_c and pi in free_p:
            take(ci, pi, f"centroid ({d:.1f} mm)")
    return pairs, sorted(free_c), sorted(free_p)


def _classify_change(c: dict[str, Any], p: dict[str, Any], interval_days: int | None, th: dict[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {"status": "stable"}
    cs, ps = c.get("size_mm"), p.get("size_mm")
    cv, pv = _volume(c), _volume(p)
    if cs is not None and ps is not None:
        cs, ps = float(cs), float(ps)
        delta = cs - ps
        rel = delta / ps if ps > 0 else math.inf if delta > 0 else 0.0
        out.update(size_mm_prior=ps, size_mm_current=cs, size_mm_delta=round(delta, 2),
                   size_rel_change=round(rel, 4) if math.isfinite(rel) else None)
        if abs(rel) >= th["size_rel_threshold"] and abs(delta) >= th["size_abs_threshold_mm"]:
            out["status"] = "increased" if delta > 0 else "decreased"
    elif cv is not None and pv is not None:
        rel = (cv - pv) / pv if pv > 0 else math.inf if cv > pv else 0.0
        if abs(rel) >= th["volume_rel_threshold"]:
            out["status"] = "increased" if cv > pv else "decreased"
    else:
        out["status"] = "not_measurable"
    if cv is not None and pv is not None:
        out.update(volume_mm3_prior=round(pv, 2), volume_mm3_current=round(cv, 2))
        if interval_days and interval_days > 0 and cv > pv > 0:
            out["volume_doubling_time_days"] = round(interval_days * math.log(2) / math.log(cv / pv), 1)
    return out


def compare(
    current: dict[str, Any] | Path | str,
    prior: dict[str, Any] | Path | str,
    **thresholds: float,
) -> dict[str, Any]:
    """Compare a current study against a prior one (see module docstring)."""
    unknown = set(thresholds) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown threshold option(s): {sorted(unknown)}")
    th = {**DEFAULTS, **{k: float(v) for k, v in thresholds.items()}}
    cur, pri = load_study(current), load_study(prior)
    identity = check_same_subject(cur, pri)  # raises IdentityError unless provably verified
    issues: list[str] = []

    cur_date, pri_date = _parse_date(cur.get("study_date")), _parse_date(pri.get("study_date"))
    interval_days = (cur_date - pri_date).days if cur_date and pri_date else None
    if interval_days is not None and interval_days < 0:
        issues.append(f"prior study date {pri_date} is after the current study date {cur_date}; check the prior")
    elif interval_days == 0:
        issues.append("current and prior studies share the same date; the prior may be the same study")
    for field in ("modality", "body_part"):
        a, b = cur.get(field), pri.get(field)
        if a and b and _norm(a) != _norm(b):
            issues.append(f"{field} differs between current ({a!r}) and prior ({b!r}); comparison may not be valid")

    cf, pf = list(cur.get("findings") or []), list(pri.get("findings") or [])
    pairs, new_idx, resolved_idx = _match(cf, pf, th["match_distance_mm"])
    findings: list[dict[str, Any]] = []
    for ci, pi, how in pairs:
        c, p = cf[ci], pf[pi]
        findings.append({"id": _finding_id(c.get("id", p.get("id"))), "label": c.get("label", p.get("label")),
                         "location": c.get("location", p.get("location")), "matched_by": how,
                         **_classify_change(c, p, interval_days, th)})
    for ci in new_idx:
        c = cf[ci]
        findings.append({"id": _finding_id(c.get("id")), "label": c.get("label"), "location": c.get("location"), "status": "new"})
    for pi in resolved_idx:
        p = pf[pi]
        findings.append({"id": _finding_id(p.get("id")), "label": p.get("label"), "location": p.get("location"), "status": "resolved"})

    measurements: dict[str, dict[str, Any]] = {}
    cm, pm = cur.get("measurements") or {}, pri.get("measurements") or {}
    for name in sorted(set(cm) | set(pm)):
        a, b = cm.get(name), pm.get(name)
        if a is None or b is None:
            measurements[name] = {"current": a, "prior": b, "status": "missing_in_prior" if b is None else "missing_in_current"}
            continue
        a, b = float(a), float(b)
        rel = (a - b) / b if b else (math.inf if a else 0.0)
        status = "stable"
        if abs(rel) >= th["measurement_rel_threshold"]:
            status = "increased" if a > b else "decreased"
        measurements[name] = {"current": a, "prior": b, "delta": round(a - b, 4),
                              "rel_change": round(rel, 4) if math.isfinite(rel) else None, "status": status}

    counts: dict[str, int] = {}
    for f in findings:
        counts[f["status"]] = counts.get(f["status"], 0) + 1
    for f in findings:
        if f["status"] == "new":
            issues.append(f"new finding vs prior: {f.get('label') or '?'} ({f.get('location') or 'location n/a'})")
        elif f["status"] == "increased":
            issues.append(f"finding increased vs prior: {f.get('label') or '?'} ({f.get('location') or 'location n/a'})")

    return {
        "identity": identity,
        "current_date": cur_date.isoformat() if cur_date else None,
        "prior_date": pri_date.isoformat() if pri_date else None,
        "interval_days": interval_days,
        "thresholds": th,
        "findings": findings,
        "summary": counts,
        "measurements": measurements,
        "issues": issues,
    }


def run(study_path: Path | str, prior: dict[str, Any] | Path | str | None = None, **thresholds: float) -> dict[str, Any]:
    """Module entry point: ``study_path`` is the current-study JSON; ``prior`` a dict/JSON path.

    If ``prior`` is None, a sidecar ``<stem>.prior.json`` next to the current
    file is used.
    """
    study_path = Path(study_path)
    if prior is None:
        sidecar = study_path.parent / (study_path.name.split(".")[0] + ".prior.json")
        if not sidecar.exists():
            raise FileNotFoundError(
                f"no prior study given and no sidecar {sidecar.name} next to {study_path.name}"
            )
        prior = sidecar
    return compare(study_path, prior, **thresholds)


__all__ = ["IdentityError", "DEFAULTS", "load_study", "compare", "run"]
