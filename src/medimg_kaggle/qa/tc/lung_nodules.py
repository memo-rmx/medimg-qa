"""tc_lung_nodules: lung nodule detection on chest CT + size follow-up vs a prior.

Backends (both upstream PyTorch, Apache-2.0, see models/catalog/tc.yaml):

- ``totalseg`` (default): TotalSegmentator ``lung_nodules`` subtask
  (segmentation). Nodules = 26-connected components of the mask; we report
  volume, volume-equivalent diameter and an axial long/short-axis estimate
  (PCA of the largest axial cross-section).
- ``monai``: MONAI Model Zoo ``lung_nodule_ct_detection`` RetinaNet bundle
  (detection boxes in world RAS mm, ``cccwhd``), see
  ``adapters/monai_lung_nodule.py``.

Follow-up: nodules are matched to a prior study by nearest centroid after
expressing both in coordinates relative to the lung centroid (a cheap
translation-only alignment; studies are not registered). Growth thresholds are
configurable; defaults follow the common "≥1.5-2 mm in mean diameter is real
growth" heuristic (Fleischner 2017 / Lung-RADS). This is decision SUPPORT only.

Identity gate: growth and doubling time are only computed when the current and
the prior study both carry an ``identity`` block with pseudonymized
``patient_pseudo_id`` / ``study_pseudo_id`` (common contract, docs/contrato_comun.md),
the patient matches and the studies differ. Otherwise ``follow_up`` is
``{"status": "rejected", "reason": ...}`` (the reason never cites ids or paths).
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

from .. import contract
from . import _ct

DEFAULT_MATCH_DISTANCE_MM = 10.0
DEFAULT_GROWTH_MM = 1.5
DEFAULT_MIN_DIAMETER_MM = 3.0


# --------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------
def axial_diameters(comp_mask: Any, spacing: tuple[float, float, float]) -> tuple[float, float]:
    """(long, short) axial diameter in mm from the largest axial cross-section.

    Uses PCA of the in-plane pixel coordinates: for a uniformly filled ellipse
    the variance along a principal axis is a²/4 (a = semi-axis), so the full
    diameter is 4·sqrt(variance). Small nodules are floored at the pixel size.
    """
    np = _ct._np()
    areas = comp_mask.sum(axis=(0, 1))
    z = int(np.argmax(areas))
    xs, ys = np.nonzero(comp_mask[:, :, z])
    pts = np.stack([xs * spacing[0], ys * spacing[1]], axis=1).astype(float)
    if len(pts) < 3:
        d = float(max(spacing[0], spacing[1]) * max(1, len(pts)))
        return round(d, 1), round(d, 1)
    eig = np.sort(np.linalg.eigvalsh(np.cov(pts, rowvar=False)))[::-1]
    long_d = max(4.0 * math.sqrt(max(eig[0], 0.0)), spacing[0])
    short_d = max(4.0 * math.sqrt(max(eig[1], 0.0)), spacing[1])
    return round(long_d, 1), round(short_d, 1)


def _equiv_diameter(volume_mm3: float) -> float:
    return round((6.0 * volume_mm3 / math.pi) ** (1.0 / 3.0), 1)


def nodules_from_mask(mask: Any, vol: _ct.Volume, min_diameter_mm: float = DEFAULT_MIN_DIAMETER_MM) -> list[dict]:
    min_vol = math.pi / 6.0 * min_diameter_mm**3
    out = []
    for c in _ct.components(mask, vol, min_volume_mm3=min_vol):
        long_d, short_d = axial_diameters(c["mask"], vol.spacing)
        out.append(
            {
                "centroid_mm": c["centroid_mm"],
                "volume_mm3": round(c["volume_mm3"], 1),
                "equivalent_diameter_mm": _equiv_diameter(c["volume_mm3"]),
                "long_axis_mm": long_d,
                "short_axis_mm": short_d,
                "mean_diameter_mm": round((long_d + short_d) / 2.0, 1),
            }
        )
    return _number(out)


def nodules_from_boxes(detections: list[dict], score_threshold: float = 0.5) -> list[dict]:
    """Convert MONAI ``cccwhd`` world boxes (+scores) into nodule records."""
    out = []
    for det in detections:
        boxes, scores = det.get("box", []), det.get("label_scores", [])
        for box, score in zip(boxes, scores):
            if float(score) < score_threshold:
                continue
            cx, cy, cz, w, h, d = (float(v) for v in box)
            long_d, short_d = sorted((abs(w), abs(h)), reverse=True)
            vol = math.pi / 6.0 * abs(w * h * d)  # ellipsoid inscribed in the box
            out.append(
                {
                    "centroid_mm": [round(cx, 2), round(cy, 2), round(cz, 2)],
                    "volume_mm3": round(vol, 1),
                    "equivalent_diameter_mm": _equiv_diameter(vol),
                    "long_axis_mm": round(long_d, 1),
                    "short_axis_mm": round(short_d, 1),
                    "mean_diameter_mm": round((long_d + short_d) / 2.0, 1),
                    "score": round(float(score), 3),
                }
            )
    return _number(out)


def _number(nodules: list[dict]) -> list[dict]:
    nodules.sort(key=lambda n: -n["volume_mm3"])
    for i, n in enumerate(nodules, start=1):
        n["id"] = i
    return nodules


def size_category(mean_diameter_mm: float) -> str:
    """Coarse Fleischner-style size bucket for a solid nodule (support label only)."""
    if mean_diameter_mm < 6:
        return "<6mm"
    if mean_diameter_mm <= 8:
        return "6-8mm"
    return ">8mm"


# --------------------------------------------------------------------------
# Follow-up comparison
# --------------------------------------------------------------------------
def _rel(n: dict, ref: list[float] | None) -> list[float]:
    c = n["centroid_mm"]
    return [c[i] - ref[i] for i in range(3)] if ref else list(c)


def compare_with_prior(
    current: list[dict],
    prior: list[dict],
    *,
    current_ref_mm: list[float] | None = None,
    prior_ref_mm: list[float] | None = None,
    max_distance_mm: float = DEFAULT_MATCH_DISTANCE_MM,
    growth_threshold_mm: float = DEFAULT_GROWTH_MM,
    interval_days: float | None = None,
) -> dict[str, Any]:
    """Greedy nearest-centroid matching of current vs prior nodules.

    Returns per-nodule status ``new`` / ``grown`` / ``stable`` / ``shrunk`` and
    the list of ``resolved`` prior nodules. If ``interval_days`` is given the
    volume doubling time (days) is reported for matched nodules.
    """
    pairs = []
    for i, c in enumerate(current):
        for j, p in enumerate(prior):
            a, b = _rel(c, current_ref_mm), _rel(p, prior_ref_mm)
            dist = math.dist(a, b)
            if dist <= max_distance_mm:
                pairs.append((dist, i, j))
    pairs.sort()
    used_c, used_p, match = set(), set(), {}
    for dist, i, j in pairs:
        if i in used_c or j in used_p:
            continue
        used_c.add(i)
        used_p.add(j)
        match[i] = (j, dist)

    items = []
    for i, c in enumerate(current):
        item = {"current_id": c["id"], "mean_diameter_mm": c["mean_diameter_mm"]}
        if i not in match:
            item["status"] = "new"
        else:
            j, dist = match[i]
            p = prior[j]
            delta = round(c["mean_diameter_mm"] - p["mean_diameter_mm"], 1)
            item.update(
                prior_id=p.get("id"),
                prior_mean_diameter_mm=p["mean_diameter_mm"],
                delta_mean_diameter_mm=delta,
                match_distance_mm=round(dist, 1),
            )
            if delta >= growth_threshold_mm:
                item["status"] = "grown"
            elif delta <= -growth_threshold_mm:
                item["status"] = "shrunk"
            else:
                item["status"] = "stable"
            v1, v2 = p.get("volume_mm3"), c.get("volume_mm3")
            if interval_days and v1 and v2 and v2 > v1:
                item["volume_doubling_time_days"] = round(interval_days * math.log(2) / math.log(v2 / v1), 0)
        items.append(item)
    resolved = [p.get("id") for j, p in enumerate(prior) if j not in used_p]
    statuses = [it["status"] for it in items]
    return {
        "nodules": items,
        "resolved_prior_ids": resolved,
        "summary": {s: statuses.count(s) for s in ("new", "grown", "stable", "shrunk")} | {"resolved": len(resolved)},
        "params": {"max_distance_mm": max_distance_mm, "growth_threshold_mm": growth_threshold_mm},
        "alignment": "lung-centroid translation" if current_ref_mm and prior_ref_mm else "none (raw world coordinates)",
    }


# --------------------------------------------------------------------------
# Detection pipeline
# --------------------------------------------------------------------------
def detect(
    study_path: Path | str,
    output_dir: Path | str,
    *,
    backend: str = "totalseg",
    device: str = "gpu",
    min_diameter_mm: float = DEFAULT_MIN_DIAMETER_MM,
    score_threshold: float = 0.5,
    adapter: Any = None,
    resample_masks: bool = False,
) -> dict[str, Any]:
    """Detect nodules in one study. Returns {nodules, lung_centroid_mm, backend}.

    Raises ``_ct.MaskError`` when a segmentation output is missing or not on
    the CT grid; ``run`` turns that into ``status: not_assessable``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ct_path = _ct.prepare_ct(study_path, output_dir)

    if backend == "totalseg":
        masks = _ct.segment(ct_path, output_dir / "seg_lung_nodules", "lung_nodules", device=device, adapter=adapter)
        vol = _ct.load_ct(ct_path)
        nod_mask = _ct.require_mask(masks, "lung_nodules", vol, resample=resample_masks)
        lung = _ct.require_mask(masks, "lung", vol, resample=resample_masks)
        nodules = nodules_from_mask(nod_mask, vol, min_diameter_mm=min_diameter_mm)
        lung_ref = vol.world(_ct.ndimage().center_of_mass(lung)) if lung.any() else None
    elif backend == "monai":
        from ...adapters.monai_lung_nodule import MonaiLungNoduleAdapter

        res = (adapter or MonaiLungNoduleAdapter()).run(ct_path, output_dir / "monai", device=device)
        detections = json.loads(Path(res.output_path).read_text())
        nodules = [n for n in nodules_from_boxes(detections, score_threshold) if n["mean_diameter_mm"] >= min_diameter_mm]
        lung_ref = None  # the detector does not segment lungs
    else:
        raise ValueError(f"unknown backend {backend!r} (expected 'totalseg' or 'monai')")

    for n in nodules:
        n["size_category"] = size_category(n["mean_diameter_mm"])
    return {"backend": backend, "nodules": nodules, "lung_centroid_mm": lung_ref}


def _load_prior(prior: Any) -> dict[str, Any] | None:
    if prior is None:
        return None
    if isinstance(prior, (str, Path)) and str(prior).endswith(".json"):
        prior = json.loads(Path(prior).read_text())
    if isinstance(prior, list):
        return {"nodules": prior, "lung_centroid_mm": None}
    if isinstance(prior, dict):
        return prior
    return None


def _identity(block: Any) -> dict[str, str] | None:
    """A complete, pseudonymized identity block, or None (never raises)."""
    try:
        ident = contract.extract_identity({"identity": block})
    except contract.IdentityError:
        return None
    return ident if all(ident.values()) else None  # type: ignore[return-value]


def run(study_path: Path | str, output_dir: Path | str | None = None, **opts: Any) -> dict[str, Any]:
    """tc_lung_nodules entry point.

    Options: ``backend`` (totalseg|monai), ``device``, ``min_diameter_mm``,
    ``score_threshold`` (monai), ``prior_path`` (prior CT, re-run with the same
    backend), ``prior_nodules`` (a previous result dict/list or a .json path),
    ``interval_days``, ``max_distance_mm``, ``growth_threshold_mm``, ``adapter``,
    ``identity`` (current ``{patient_pseudo_id, study_pseudo_id}``) and
    ``prior_identity`` (prior; defaults to the ``identity`` block of
    ``prior_nodules``). Without a valid identity pair the follow-up is rejected.
    """
    output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="tc_lung_nodules_"))
    common = dict(
        backend=opts.get("backend", "totalseg"),
        device=opts.get("device", "gpu"),
        min_diameter_mm=float(opts.get("min_diameter_mm", DEFAULT_MIN_DIAMETER_MM)),
        score_threshold=float(opts.get("score_threshold", 0.5)),
        adapter=opts.get("adapter"),
        resample_masks=bool(opts.get("resample_masks", False)),
    )
    result: dict[str, Any] = {"module": "tc_lung_nodules", "requires_radiologist_review": True}
    try:
        current = detect(study_path, output_dir / "current", **common)
    except _ct.MaskError as exc:
        result.update(status="not_assessable", reason=str(exc), backend=common["backend"], nodules=[], n_nodules=0)
        return _write(result, output_dir)
    result.update(status="ok", **current, n_nodules=len(current["nodules"]))
    current_identity = _identity(opts.get("identity"))
    if current_identity is not None:
        result["identity"] = current_identity  # only a complete, pseudonymized identity is exported

    prior = _load_prior(opts.get("prior_nodules"))
    wants_prior = prior is not None or bool(opts.get("prior_path"))
    if wants_prior:
        prior_identity = opts.get("prior_identity") or (prior or {}).get("identity")
        try:
            # Strict common contract: both ids on both sides, same patient, different study, no raw UIDs.
            result["follow_up_identity"] = contract.check_same_subject(
                {"identity": opts.get("identity")}, {"identity": prior_identity}
            )
        except contract.IdentityError as exc:
            result["follow_up"] = {"status": "rejected", "reason": f"identity check failed: {exc}"}
            return _write(result, output_dir)
    if prior is None and opts.get("prior_path"):
        try:
            prior = detect(opts["prior_path"], output_dir / "prior", **common)
        except _ct.MaskError as exc:
            result["follow_up"] = {"status": "not_assessable", "reason": f"prior study: {exc}"}
    if prior is not None:
        result["follow_up"] = compare_with_prior(
            current["nodules"],
            prior.get("nodules", []),
            current_ref_mm=current.get("lung_centroid_mm"),
            prior_ref_mm=prior.get("lung_centroid_mm"),
            max_distance_mm=float(opts.get("max_distance_mm", DEFAULT_MATCH_DISTANCE_MM)),
            growth_threshold_mm=float(opts.get("growth_threshold_mm", DEFAULT_GROWTH_MM)),
            interval_days=opts.get("interval_days"),
        )
        result["follow_up"]["status"] = "ok"
    return _write(result, output_dir)


def _write(result: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "lung_nodules.json"
    out.write_text(json.dumps(result, indent=2))
    result["output_path"] = str(out)
    return result
