"""tc_critical: triage flags for critical CT findings (ICH, pneumothorax, PE).

No vetted, permissively licensed, maintained upstream classifier exists for
these three findings (the RSNA Kaggle competition solutions in the catalog
have per-repo/unclear licenses and are NOT used by default). This module
therefore builds flags from Apache-2.0 TotalSegmentator subtasks plus
transparent HU rules:

- ``ich``: TotalSegmentator ``cerebral_bleed`` (intracerebral/intraparenchymal
  hemorrhage only; trained on a small dataset - upstream warns it is less
  robust). Flag if segmented volume >= ``ich_min_ml``. SAH/SDH/EDH are NOT
  covered.
- ``pneumothorax``: heuristic. Pleural air = voxels with HU <= ``ptx_hu`` that
  lie inside the thoracic cavity (``trunk_cavities``) but outside the lungs,
  mediastinum, trachea and esophagus (``total``). Reported per side.
- ``pe``: heuristic for contrast-enhanced CTPA only. Inside the intrapulmonary
  arteries (``lung_vessels``) look for low-attenuation filling defects
  (HU in [``pe_defect_hu_min``, ``pe_defect_hu_max``]) when the arteries are
  opacified (median HU >= ``pe_min_contrast_hu``); otherwise
  ``not_assessable``.

Every flag is ``validated: False`` and requires radiologist review.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from . import _ct

FINDINGS = ("ich", "pneumothorax", "pe")
#: Findings computed with home-made HU heuristics (not a trained model): they
#: are always reported with ``requires_validation: True``.
HEURISTIC_FINDINGS = frozenset({"pneumothorax", "pe"})

DEFAULTS = {
    "ich_min_ml": 0.5,
    "ptx_hu": -900.0,
    "ptx_min_ml": 2.0,
    "pe_min_contrast_hu": 200.0,
    "pe_defect_hu_min": 0.0,
    "pe_defect_hu_max": 100.0,
    "pe_min_defect_mm3": 30.0,
}

_SCREEN_ROIS = ["brain", *_ct.LUNG_LOBES, "trachea", "esophagus"]


def _ml(nvox: int, vol: _ct.Volume) -> float:
    return round(nvox * vol.voxel_volume_mm3 / 1000.0, 2)


def assess_ich(vol: _ct.Volume, bleed_mask: Any, brain_mask: Any, p: dict) -> dict[str, Any]:
    if not brain_mask.any():
        return {"status": "not_assessable", "reason": "brain not in field of view"}
    volume_ml = _ml(int(bleed_mask.sum()), vol)
    return {
        "status": "flag" if volume_ml >= p["ich_min_ml"] else "no_flag",
        "intraparenchymal_hemorrhage_ml": volume_ml,
        "threshold_ml": p["ich_min_ml"],
        "method": "TotalSegmentator cerebral_bleed volume",
        "covers": "intracerebral/intraparenchymal hemorrhage only (not SAH/SDH/EDH)",
    }


def assess_pneumothorax(vol: _ct.Volume, cavity: Any, lungs: Any, exclude: Any, p: dict) -> dict[str, Any]:
    np = _ct._np()
    ndi = _ct.ndimage()
    if not lungs.any() or not cavity.any():
        return {"status": "not_assessable", "reason": "lungs/thoracic cavity not segmented"}
    # Dilate the lung mask by one voxel to discount partial-volume rims.
    lungs_d = ndi.binary_dilation(lungs, iterations=1)
    air = cavity & ~lungs_d & ~exclude & (vol.data <= p["ptx_hu"])
    # Ignore isolated specks (noise) - keep components >= 0.1 mL.
    comps = _ct.components(air, vol, min_volume_mm3=100.0)
    # Side: in RAS+ world coordinates +x points to the patient's right.
    xs = np.nonzero(cavity)[0]
    mid_x = vol.world([float(xs.mean()), 0.0, 0.0])[0]
    sides = {"right": 0.0, "left": 0.0}
    for c in comps:
        side = "right" if c["centroid_mm"][0] > mid_x else "left"
        sides[side] += c["volume_mm3"] / 1000.0
    sides = {k: round(v, 2) for k, v in sides.items()}
    flagged = [k for k, v in sides.items() if v >= p["ptx_min_ml"]]
    return {
        "status": "flag" if flagged else "no_flag",
        "pleural_air_ml": sides,
        "flagged_sides": flagged,
        "threshold_ml": p["ptx_min_ml"],
        "method": "heuristic: HU<=%g in thoracic cavity outside lungs/mediastinum/airway" % p["ptx_hu"],
    }


def assess_pe(vol: _ct.Volume, arteries: Any, p: dict) -> dict[str, Any]:
    np = _ct._np()
    ndi = _ct.ndimage()
    if not arteries.any():
        return {"status": "not_assessable", "reason": "pulmonary arteries not segmented"}
    core = ndi.binary_erosion(arteries, iterations=1)
    if not core.any():
        core = arteries
    median_hu = float(np.median(vol.data[core]))
    if median_hu < p["pe_min_contrast_hu"]:
        return {
            "status": "not_assessable",
            "reason": f"pulmonary arteries not opacified (median {median_hu:.0f} HU < {p['pe_min_contrast_hu']:.0f}); not a CTPA?",
            "arterial_median_hu": round(median_hu, 1),
        }
    defect = core & (vol.data >= p["pe_defect_hu_min"]) & (vol.data <= p["pe_defect_hu_max"])
    comps = _ct.components(defect, vol, min_volume_mm3=p["pe_min_defect_mm3"])
    return {
        "status": "flag" if comps else "no_flag",
        "arterial_median_hu": round(median_hu, 1),
        "n_filling_defects": len(comps),
        "filling_defects": [{"centroid_mm": c["centroid_mm"], "volume_mm3": round(c["volume_mm3"], 1)} for c in comps],
        "method": "heuristic: low-HU filling defects inside opacified lung arteries (TotalSegmentator lung_vessels)",
    }


def run(study_path: Path | str, output_dir: Path | str | None = None, **opts: Any) -> dict[str, Any]:
    """tc_critical entry point.

    Options: ``findings`` (subset of ich/pneumothorax/pe; default all, each
    skipped as not_assessable when its anatomy is outside the FOV), ``device``,
    ``adapter`` (TotalSegmentator adapter override, for tests) and any
    threshold in ``DEFAULTS``.
    """
    output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="tc_critical_"))
    output_dir.mkdir(parents=True, exist_ok=True)
    findings = tuple(opts.get("findings") or FINDINGS)
    unknown = set(findings) - set(FINDINGS)
    if unknown:
        raise ValueError(f"unknown findings {sorted(unknown)}; expected subset of {FINDINGS}")
    p = {k: float(opts.get(k, v)) for k, v in DEFAULTS.items()}
    seg_kw = {"device": opts.get("device", "gpu"), "adapter": opts.get("adapter")}

    rs = bool(opts.get("resample_masks", False))
    ct_path = _ct.prepare_ct(study_path, output_dir)
    vol = _ct.load_ct(ct_path)

    def need(masks: dict, name: str):
        return _ct.require_mask(masks, name, vol, resample=rs)

    results: dict[str, Any] = {}
    try:
        screen = _ct.segment(ct_path, output_dir / "seg_total", "total", roi_subset=_SCREEN_ROIS, fast=True, **seg_kw)
        m = {name: need(screen, name) for name in _SCREEN_ROIS}
    except _ct.MaskError as exc:
        # Without the screening masks no finding can be assessed: never fall back to empty masks.
        results = {f: {"status": "not_assessable", "reason": f"screening segmentation: {exc}"} for f in findings}
        m = None
    if m is not None:
        brain = m["brain"]
        lungs = _ct.union((m[k] for k in _ct.LUNG_LOBES), vol)

        def ich():
            if not brain.any():
                return {"status": "not_assessable", "reason": "brain not in field of view"}
            bleed = _ct.segment(ct_path, output_dir / "seg_cerebral_bleed", "cerebral_bleed", **seg_kw)
            return assess_ich(vol, need(bleed, "intracerebral_hemorrhage"), brain, p)

        def pneumothorax():
            if not lungs.any():
                return {"status": "not_assessable", "reason": "lungs not in field of view"}
            cav = _ct.segment(ct_path, output_dir / "seg_trunk_cavities", "trunk_cavities", **seg_kw)
            exclude = need(cav, "mediastinum") | m["trachea"] | m["esophagus"]
            return assess_pneumothorax(vol, need(cav, "thoracic_cavity"), lungs, exclude, p)

        def pe():
            if not lungs.any():
                return {"status": "not_assessable", "reason": "lungs not in field of view"}
            ves = _ct.segment(ct_path, output_dir / "seg_lung_vessels", "lung_vessels", **seg_kw)
            return assess_pe(vol, need(ves, "lung_arteries"), p)

        for name, fn in (("ich", ich), ("pneumothorax", pneumothorax), ("pe", pe)):
            if name not in findings:
                continue
            try:
                results[name] = fn()
            except _ct.MaskError as exc:
                results[name] = {"status": "not_assessable", "reason": str(exc)}

    for name, r in results.items():
        r["validated"] = False
        r["requires_validation"] = name in HEURISTIC_FINDINGS
        if r["requires_validation"]:
            r["validation_note"] = (
                "HU-rule heuristic designed for this repo, never validated against a reference standard; "
                "do not use as a negative/positive rule-out without local validation"
            )
    out = {
        "module": "tc_critical",
        "findings": results,
        "any_flag": any(r["status"] == "flag" for r in results.values()),
        "requires_validation": sorted(n for n, r in results.items() if r["requires_validation"]),
        "params": p,
        "requires_radiologist_review": True,
    }
    path = output_dir / "critical.json"
    path.write_text(json.dumps(out, indent=2))
    out["output_path"] = str(path)
    return out
