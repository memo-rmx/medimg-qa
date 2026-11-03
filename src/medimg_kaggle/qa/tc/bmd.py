"""tc_bmd: opportunistic bone mineral density flag from routine CT.

Method (Pickhardt et al., Ann Intern Med 2013;158:588-595): mean attenuation
(HU) of the trabecular bone of the L1 vertebral body. Reference cut-offs from
that study (non-contrast and portal-venous CT were pooled):
L1 <= 110 HU -> high specificity for osteoporosis; <= 160 HU -> high
sensitivity; > 160 HU -> osteoporosis unlikely. Thresholds are configurable.

Segmentation: TotalSegmentator ``total`` (Apache-2.0) vertebra masks. The
trabecular ROI is the vertebra mask eroded by ``erosion_mm`` (removes the
cortex) and restricted to its anterior half (removes the posterior elements,
since the ``total`` vertebra label includes the arch). Falls back to T12 / L2
when L1 is not fully in the FOV.

The flag is an opportunistic SCREENING aid, not a DXA T-score substitute.
IV contrast raises trabecular HU (~+10-20 HU in portal phase) - reported as a
caveat when the aorta is opacified.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from . import _ct

LEVELS = ("vertebrae_L1", "vertebrae_T12", "vertebrae_L2")
DEFAULT_OSTEOPOROSIS_HU = 110.0
DEFAULT_NORMAL_HU = 160.0
MIN_ROI_VOXELS = 50


def classify(hu: float, osteoporosis_hu: float = DEFAULT_OSTEOPOROSIS_HU, normal_hu: float = DEFAULT_NORMAL_HU) -> str:
    if hu <= osteoporosis_hu:
        return "osteoporosis_likely"
    if hu <= normal_hu:
        return "low_bmd_possible"
    return "normal_likely"


def trabecular_roi(vert: Any, vol: _ct.Volume, erosion_mm: float = 3.0) -> Any:
    """Eroded anterior half of a vertebra mask (vertebral body trabecular core)."""
    np = _ct._np()
    ndi = _ct.ndimage()
    it = max(1, int(round(erosion_mm / min(vol.spacing[:2]))))
    core = ndi.binary_erosion(vert, iterations=it)
    if not core.any():
        return core
    # RAS canonical: axis 1 = posterior -> anterior. Keep the anterior half.
    ys = np.nonzero(vert)[1]
    mid = (ys.min() + ys.max()) / 2.0
    keep = np.zeros_like(core)
    keep[:, int(np.ceil(mid)) :, :] = True
    return core & keep


def run(study_path: Path | str, output_dir: Path | str | None = None, **opts: Any) -> dict[str, Any]:
    """tc_bmd entry point.

    Options: ``levels`` (ordered preference, default L1, T12, L2),
    ``erosion_mm``, ``osteoporosis_hu``, ``normal_hu``, ``device``, ``adapter``.
    """
    output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="tc_bmd_"))
    output_dir.mkdir(parents=True, exist_ok=True)
    np = _ct._np()
    levels = tuple(opts.get("levels") or LEVELS)
    o_hu = float(opts.get("osteoporosis_hu", DEFAULT_OSTEOPOROSIS_HU))
    n_hu = float(opts.get("normal_hu", DEFAULT_NORMAL_HU))

    ct_path = _ct.prepare_ct(study_path, output_dir)
    vol = _ct.load_ct(ct_path)
    masks = _ct.segment(
        ct_path,
        output_dir / "seg_total",
        "total",
        roi_subset=[*levels, "aorta"],
        fast=False,
        device=opts.get("device", "gpu"),
        adapter=opts.get("adapter"),
    )

    per_level: dict[str, Any] = {}
    chosen = None
    rs = bool(opts.get("resample_masks", False))
    for level in levels:
        try:
            vert = _ct.require_mask(masks, level, vol, resample=rs)
        except _ct.MissingMaskError as exc:
            per_level[level] = {"status": "mask_missing", "reason": str(exc)}
            continue
        except _ct.MaskGeometryError as exc:
            per_level[level] = {"status": "mask_geometry_mismatch", "reason": str(exc)}
            continue
        if not vert.any():
            # Valid empty segmentation: the vertebra is outside the field of view.
            per_level[level] = {"status": "not_in_fov"}
            continue
        roi = trabecular_roi(vert, vol, float(opts.get("erosion_mm", 3.0)))
        n = int(roi.sum())
        if n < MIN_ROI_VOXELS:
            per_level[level] = {"status": "roi_too_small", "roi_voxels": n}
            continue
        vals = vol.data[roi]
        per_level[level] = {
            "status": "ok",
            "mean_hu": round(float(vals.mean()), 1),
            "median_hu": round(float(np.median(vals)), 1),
            "sd_hu": round(float(vals.std()), 1),
            "roi_voxels": n,
        }
        if chosen is None:
            chosen = level

    result: dict[str, Any] = {
        "module": "tc_bmd",
        "levels": per_level,
        "thresholds_hu": {"osteoporosis_likely_le": o_hu, "normal_likely_gt": n_hu},
        "reference": "Pickhardt PJ et al. Ann Intern Med 2013;158(8):588-595 (L1 trabecular HU)",
        "validated": False,
        "requires_radiologist_review": True,
    }
    if chosen is None:
        reasons = {k: v["status"] for k, v in per_level.items()}
        result.update(status="not_assessable", reason=f"no usable vertebra among {list(levels)}: {reasons}")
    else:
        hu = per_level[chosen]["mean_hu"]
        result.update(status="ok", level_used=chosen, trabecular_hu=hu, classification=classify(hu, o_hu, n_hu))
        if chosen != "vertebrae_L1":
            result["caveat_level"] = "thresholds were derived for L1; using an adjacent level"
        try:
            aorta = _ct.require_mask(masks, "aorta", vol, resample=rs)
        except _ct.MaskError as exc:
            aorta = None
            result["caveat_contrast"] = f"contrast phase not checked ({exc})"
        if aorta is not None and aorta.any():
            aorta_hu = float(np.median(vol.data[aorta]))
            result["aorta_median_hu"] = round(aorta_hu, 1)
            if aorta_hu > 150:
                result["caveat_contrast"] = "IV contrast detected (aorta > 150 HU): trabecular HU may be overestimated"

    path = output_dir / "bmd.json"
    path.write_text(json.dumps(result, indent=2))
    result["output_path"] = str(path)
    return result
