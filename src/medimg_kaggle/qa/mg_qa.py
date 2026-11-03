"""Mammography (MG) QA modules: mg_density, mg_mass_calc, mg_prior_comparison.

Research/QA support only, NOT a medical device: every output must be reviewed
by a qualified radiologist. Inputs must be de-identified.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

from ..pseudonym import pseudonymization_info

#: Options consumed here that must not be forwarded to adapters.
_RUNNER_OPTS = ("order",)


def _adapter_opts(opts: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in opts.items() if k not in _RUNNER_OPTS}


def _out_dir(opts: dict[str, Any], prefix: str) -> Path:
    return Path(opts.pop("output_dir", None) or tempfile.mkdtemp(prefix=prefix))


def run_density(study_path: Path | str, **opts: Any) -> dict[str, Any]:
    """BI-RADS density (a/b/c/d) from a 4-view study via the NYU density model."""
    from ..adapters.mg_density_adapter import MgDensityAdapter

    output_dir = _out_dir(opts, "mg_density_")
    result = MgDensityAdapter().run(Path(study_path), output_dir, **_adapter_opts(opts))
    return {"output_path": str(result.output_path), **result.metadata}


def run_mass_calc(study_path: Path | str, **opts: Any) -> dict[str, Any]:
    """Per-view benign/malignant probabilities and suspicious regions via GMIC."""
    from ..adapters.mg_mass_calc_adapter import MgMassCalcAdapter

    output_dir = _out_dir(opts, "mg_mass_calc_")
    result = MgMassCalcAdapter().run(Path(study_path), output_dir, **_adapter_opts(opts))
    return {"output_path": str(result.output_path), **result.metadata}


# --- prior comparison -------------------------------------------------------


def _normalized_bbox(finding: dict[str, Any], per_view: dict[str, Any]) -> list[float] | None:
    shape = (per_view.get(finding.get("view"), {}) or {}).get("image_shape") or finding.get("image_shape")
    bbox = finding.get("bbox")
    if not bbox or not shape:
        return None
    h, w = float(shape[0]), float(shape[1])
    return [bbox[0] / h, bbox[1] / w, bbox[2] / h, bbox[3] / w]


def _iou(a: list[float], b: list[float]) -> float:
    iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ix = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iy * ix
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])  # noqa: E731
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def _center_dist(a: list[float], b: list[float]) -> float:
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5


def compare_findings(
    current: dict[str, Any],
    prior: dict[str, Any],
    iou_threshold: float = 0.1,
    center_threshold: float = 0.1,
    growth_ratio: float = 1.5,
) -> dict[str, Any]:
    """Match current vs prior findings by view + saliency class + normalized position.

    Without image registration, matching uses normalized bounding boxes
    (IoU, or centre distance as fallback); breast positioning differences
    between exams can cause spurious new/resolved pairs - review is mandatory.
    """
    cur_pv, pri_pv = current.get("per_view", {}), prior.get("per_view", {})
    cur = [(f, _normalized_bbox(f, cur_pv)) for f in current.get("findings", [])]
    pri = [(f, _normalized_bbox(f, pri_pv)) for f in prior.get("findings", [])]
    used: set[int] = set()
    out: dict[str, list[dict[str, Any]]] = {"new": [], "stable": [], "grown": [], "reduced": [], "resolved": []}
    for f, nb in cur:
        best, best_score = None, -1.0
        for j, (p, pb) in enumerate(pri):
            if j in used or nb is None or pb is None:
                continue
            if p.get("view") != f.get("view") or p.get("saliency_class", p.get("type")) != f.get("saliency_class", f.get("type")):
                continue
            iou = _iou(nb, pb)
            if iou >= iou_threshold or _center_dist(nb, pb) <= center_threshold:
                score = iou + (1.0 - _center_dist(nb, pb))
                if score > best_score:
                    best, best_score = j, score
        if best is None:
            out["new"].append(f)
            continue
        used.add(best)
        p, pb = pri[best]
        area = lambda r: max(1e-9, (r[2] - r[0]) * (r[3] - r[1]))  # noqa: E731
        ratio = area(nb) / area(pb)
        pair = {"current": f, "prior": p, "area_ratio": round(ratio, 3)}
        if ratio >= growth_ratio:
            out["grown"].append(pair)
        elif ratio <= 1.0 / growth_ratio:
            out["reduced"].append(pair)
        else:
            out["stable"].append(pair)
    out["resolved"] = [p for j, (p, _) in enumerate(pri) if j not in used]
    return out


def compare_density(current: dict[str, Any] | None, prior: dict[str, Any] | None) -> dict[str, Any] | None:
    if not current or not prior or "birads_density" not in current or "birads_density" not in prior:
        return None
    order = "abcd"
    delta = order.index(current["birads_density"]) - order.index(prior["birads_density"])
    return {"current": current["birads_density"], "prior": prior["birads_density"],
            "change": "increased" if delta > 0 else "decreased" if delta < 0 else "unchanged", "delta": delta}


#: Same identity keys as the common contract (qa/contract.py on the common branch).
IDENTITY_KEYS = ("patient_pseudo_id", "study_pseudo_id")
_RAW_UID_RE = re.compile(r"^\d+(\.\d+)+$")


def _identity_of(part: dict[str, Any], label: str) -> tuple[tuple[str, str], str | None]:
    """Validated ``identity`` block of one result (+ the key fingerprint, if any)."""
    from .mg_common import PatientMismatchError

    block = part.get("identity")
    if not isinstance(block, dict):
        raise PatientMismatchError(
            f"{label} result has no identity block (patient_pseudo_id/study_pseudo_id): "
            "cannot verify it is the same patient"
        )
    values = []
    for key in IDENTITY_KEYS:
        value = block.get(key)
        if value is None or str(value).strip() == "":
            raise PatientMismatchError(f"{label} identity.{key} is missing: cannot verify it is the same patient")
        value = str(value).strip()
        if _RAW_UID_RE.match(value):
            raise PatientMismatchError(f"{label} identity.{key} looks like a raw DICOM UID; pseudonymize it before export")
        values.append(value)
    pseudo = part.get("pseudonymization")
    key_id = pseudo.get("key_id") if isinstance(pseudo, dict) else None
    return (values[0], values[1]), key_id or None


def _identity(summary: dict[str, Any], label: str) -> dict[str, Any]:
    """Identity of a summary; mass_calc and density parts must agree."""
    from .mg_common import PatientMismatchError

    parts = [p for p in (summary.get("mass_calc"), summary.get("density")) if p]
    if not parts:
        raise PatientMismatchError(f"{label} result has no identity block: cannot verify it is the same patient")
    found = [_identity_of(p, label) for p in parts]
    ids = {i for i, _ in found}
    keys = {k for _, k in found if k}
    if len(ids) > 1 or len(keys) > 1:
        raise PatientMismatchError(f"{label} mass/calc and density results come from different studies")
    pseudo = next((p["pseudonymization"] for p in parts if isinstance(p.get("pseudonymization"), dict)), None)
    return {"identity": dict(zip(IDENTITY_KEYS, ids.pop())), "key_id": keys.pop() if keys else None,
            "pseudonymization": pseudo}


def check_same_patient(current: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
    """Identity contract for a current/prior pair (stricter than 'unverified').

    Raises PatientMismatchError unless both sides carry patient_pseudo_id and
    study_pseudo_id, the patient matches and the studies differ. Returns the
    ``identity`` block of the comparison with ``status: "verified"``.
    """
    from .mg_common import PatientMismatchError

    cur = current.get("identity", current)
    pri = prior.get("identity", prior)
    for label, ident in (("current", cur), ("prior", pri)):
        _identity_of({"identity": ident}, label)
    ck, pk = current.get("key_id"), prior.get("key_id")
    if ck and pk and ck != pk:
        raise PatientMismatchError(
            "current and prior pseudonyms were made with different keys; set the same "
            "MEDIMG_PSEUDO_KEY for both runs to compare them"
        )
    if cur["patient_pseudo_id"] != pri["patient_pseudo_id"]:
        raise PatientMismatchError("prior study belongs to a different patient (patient_pseudo_id mismatch)")
    if cur["study_pseudo_id"] == pri["study_pseudo_id"]:
        raise PatientMismatchError("prior is the same study as the current one (study_pseudo_id match)")
    return {
        "status": "verified",
        "patient_pseudo_id": cur["patient_pseudo_id"],
        "study_pseudo_id": cur["study_pseudo_id"],
        "prior_study_pseudo_id": pri["study_pseudo_id"],
    }


def _summary_from_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "mass_calc" in data or "density" in data:
        return {"mass_calc": data.get("mass_calc") or {}, "density": data.get("density"), "study": None}
    if "birads_density" in data:
        return {"mass_calc": {}, "density": data, "study": None}
    return {"mass_calc": data, "density": None, "study": None}


def _summarize(path: Path, opts: dict[str, Any], with_density: bool, label: str) -> dict[str, Any]:
    """Load a saved MG result JSON, or run the MG models on a study directory/file."""
    from . import mg_common

    if path.is_file() and path.suffix.lower() == ".json":
        return _summary_from_json(path)
    study = mg_common.load_study(path, required=mg_common.VIEWS if with_density else (),
                                 **mg_common.study_opts(opts))
    base = Path(opts.get("output_dir") or tempfile.mkdtemp(prefix="mg_prior_")) / label
    model_opts = {k: v for k, v in opts.items()
                  if k not in {"output_dir", "prior_path", "study", "view_overrides", "prior_view_overrides", *_RUNNER_OPTS}}
    summary = {"mass_calc": run_mass_calc(path, output_dir=base / "mass_calc", study=study, **model_opts),
               "density": None, "study": study}
    if with_density:
        summary["density"] = run_density(path, output_dir=base / "density", study=study, **model_opts)
    return summary


def run_prior_comparison(study_path: Path | str, **opts: Any) -> dict[str, Any]:
    """Compare the current MG study against a prior one (new/stable/grown/reduced/resolved).

    ``study_path`` and ``prior_path`` may each be a study (DICOM dir/file,
    analysed with mg_mass_calc and optionally mg_density) or a JSON result
    saved by those modules. ``prior_path`` can also come from the order
    sidecar (``order['prior_path']``), so Kaggle jobs need no runner change.
    Both must be different studies of the same patient (keyed pseudonyms of
    PatientID/StudyInstanceUID in ``identity``, same MEDIMG_PSEUDO_KEY); otherwise
    PatientMismatchError. Outputs carry pseudonyms only, never paths.
    """
    order = opts.get("order") or {}
    prior_path = opts.get("prior_path") or order.get("prior_path")
    if not prior_path:
        raise ValueError("mg_prior_comparison needs prior_path (option or order sidecar 'prior_path')")
    study_path, prior_path = Path(study_path), Path(prior_path)
    if not prior_path.is_absolute() and not prior_path.exists():
        prior_path = study_path.parent / prior_path  # sidecar paths relative to the study
    with_density = bool(opts.get("with_density", True))
    current = _summarize(study_path, opts, with_density, "current")
    prior_opts = {**opts, "view_overrides": opts.get("prior_view_overrides")}
    prior = _summarize(prior_path, prior_opts, with_density, "prior")
    cur_id, pri_id = _identity(current, "current"), _identity(prior, "prior")
    identity = check_same_patient(cur_id, pri_id)
    cur_study, pri_study = current["study"], prior["study"]
    if cur_study and pri_study and cur_study.study_date and pri_study.study_date \
            and pri_study.study_date >= cur_study.study_date:
        raise ValueError("prior study is not older than the current study (StudyDate)")

    matches = compare_findings(
        current["mass_calc"], prior["mass_calc"],
        iou_threshold=float(opts.get("iou_threshold", 0.1)),
        center_threshold=float(opts.get("center_threshold", 0.1)),
        growth_ratio=float(opts.get("growth_ratio", 1.5)),
    )
    density = compare_density(current["density"], prior["density"])
    issues = []
    for f in matches["new"]:
        issues.append(f"new {f.get('saliency_class', '')} region on {f.get('view')} (score {f.get('score')}) not present on prior")
    for pair in matches["grown"]:
        issues.append(f"{pair['current'].get('view')} region grew x{pair['area_ratio']} vs prior")
    if density and density["change"] != "unchanged":
        issues.append(f"BI-RADS density {density['change']}: {density['prior']} -> {density['current']}")
    for view, cur_v in (current["mass_calc"].get("per_view") or {}).items():
        pri_v = (prior["mass_calc"].get("per_view") or {}).get(view)
        if pri_v and cur_v.get("malignant_prob", 0) - pri_v.get("malignant_prob", 0) >= float(opts.get("malignant_delta", 0.2)):
            issues.append(f"{view} malignant probability rose {pri_v['malignant_prob']} -> {cur_v['malignant_prob']}")

    result = {
        "counts": {k: len(v) for k, v in matches.items()},
        "matches": matches,
        "density": density,
        "issues": issues,
        "identity": {k: identity[k] for k in IDENTITY_KEYS},
        "prior_identity": {"patient_pseudo_id": identity["patient_pseudo_id"],
                           "study_pseudo_id": identity["prior_study_pseudo_id"]},
        "identity_status": identity["status"],
        "pseudonymization": cur_id["pseudonymization"] or pri_id["pseudonymization"] or pseudonymization_info(),
        "note": "Matching uses normalized positions without registration; radiologist review required.",
    }
    if opts.get("output_dir"):
        out = Path(opts["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "mg_prior_comparison.json").write_text(json.dumps(result, indent=2))
    return result
