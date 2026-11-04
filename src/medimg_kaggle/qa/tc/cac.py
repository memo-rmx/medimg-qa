"""tc_cac: coronary artery calcium (Agatston-like) score from non-contrast CT.

Scoring (``agatston``) follows Agatston et al. 1990: per axial slice, 2D
8-connected lesions with HU >= 130 and area >= ``min_area_mm2`` inside the
coronary region; each lesion contributes area_mm2 x density weight
(peak HU 130-199 -> 1, 200-299 -> 2, 300-399 -> 3, >= 400 -> 4). The standard
protocol uses 3 mm slices; for other slice spacings the score is scaled by
``slice_mm / 3`` (approximation, reported as such).

Coronary region:

- default ``region="heart"``: TotalSegmentator ``total`` (Apache-2.0) heart
  mask dilated by ``heart_margin_mm`` minus a dilated aorta and thoracic bones.
  This is a PROXY: valve/annular calcifications inside the heart are counted.
- ``region="coronary"``: TotalSegmentator ``coronary_arteries`` subtask. Its
  license terms (free non-commercial academic or paid commercial license from
  the University of Basel) are informational only here, but upstream needs a
  license key to download the weights, so ``region="coronary"`` requires
  ``license_number=...`` (missing key -> clear ``ValueError``, no paths). The
  old ``allow_licensed`` option is accepted and ignored.

Contrast-enhanced scans are reported ``not_assessable`` (the 130 HU threshold
is meaningless with iodinated blood pool).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from . import _ct

HU_THRESHOLD = 130.0
CATEGORIES = ((0, "0 (no detectable CAC)"), (10, "1-10 (minimal)"), (100, "11-100 (mild)"), (400, "101-400 (moderate)"))

_BONES = (
    ["sternum", "costal_cartilages"]
    + [f"vertebrae_T{i}" for i in range(1, 13)]
    + [f"rib_{s}_{i}" for s in ("left", "right") for i in range(1, 13)]
)
_HEART_ROIS = ["heart", "aorta", *_BONES]


def density_weight(peak_hu: float) -> int:
    if peak_hu >= 400:
        return 4
    if peak_hu >= 300:
        return 3
    if peak_hu >= 200:
        return 2
    if peak_hu >= HU_THRESHOLD:
        return 1
    return 0


def category(score: float) -> str:
    for upper, label in CATEGORIES:
        if score <= upper:
            return label
    return ">400 (severe)"


def agatston(vol: _ct.Volume, region: Any, min_area_mm2: float = 1.0) -> dict[str, Any]:
    """Agatston-like score of calcified lesions (HU >= 130) inside ``region``."""
    np = _ct._np()
    ndi = _ct.ndimage()
    px_area = vol.spacing[0] * vol.spacing[1]
    slice_mm = vol.spacing[2]
    calc = region & (vol.data >= HU_THRESHOLD)
    raw, lesions, calc_vol_mm3 = 0.0, 0, 0.0
    eight = np.ones((3, 3), dtype=bool)
    for z in np.nonzero(calc.any(axis=(0, 1)))[0]:
        lab, n = ndi.label(calc[:, :, z], structure=eight)
        sl = vol.data[:, :, z]
        for idx in range(1, n + 1):
            comp = lab == idx
            area = float(comp.sum()) * px_area
            if area < min_area_mm2:
                continue
            raw += area * density_weight(float(sl[comp].max()))
            calc_vol_mm3 += area * slice_mm
            lesions += 1
    score = raw * slice_mm / 3.0
    return {
        "agatston_score": round(score, 1),
        "agatston_raw_unscaled": round(raw, 1),
        "slice_thickness_mm": round(slice_mm, 3),
        "slice_scaling": "score x slice_mm/3 (standard protocol is 3 mm)",
        "calcium_volume_mm3": round(calc_vol_mm3, 1),
        "n_lesion_slices": lesions,
        "category": category(score),
    }


def _dilate_mm(mask: Any, vol: _ct.Volume, mm: float) -> Any:
    if mm <= 0 or not mask.any():
        return mask
    ndi = _ct.ndimage()
    it = max(1, int(round(mm / min(vol.spacing))))
    return ndi.binary_dilation(mask, iterations=it)


def run(study_path: Path | str, output_dir: Path | str | None = None, **opts: Any) -> dict[str, Any]:
    """tc_cac entry point.

    Options: ``region`` (heart|coronary), ``license_number`` (required by upstream
    for ``region="coronary"``; ``allow_licensed`` is ignored),
    ``heart_margin_mm`` (default 5), ``min_area_mm2`` (default 1),
    ``max_blood_hu`` (contrast check, default 150), ``device``, ``adapter``.
    """
    output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="tc_cac_"))
    output_dir.mkdir(parents=True, exist_ok=True)
    np = _ct._np()
    region_kind = opts.get("region", "heart")
    seg_kw = {"device": opts.get("device", "gpu"), "adapter": opts.get("adapter")}

    if region_kind not in ("heart", "coronary"):
        raise ValueError(f"unknown region {region_kind!r} (expected 'heart' or 'coronary')")
    if region_kind == "coronary" and not str(opts.get("license_number") or "").strip():
        # Upstream requirement (TotalSegmentator will not download these weights without a key),
        # not a license block of ours: fail early, before any segmentation.
        raise ValueError(
            "region='coronary' uses the TotalSegmentator coronary_arteries task, which requires a "
            "license_number (TotalSegmentator license key) to download its weights; none was given"
        )
    rs = bool(opts.get("resample_masks", False))

    result: dict[str, Any] = {
        "module": "tc_cac",
        "region": region_kind,
        "validated": False,
        # The default heart-region proxy is this repo's approximation of the
        # coronary tree (counts valve/annular calcium): flag it explicitly.
        "requires_validation": region_kind == "heart",
        "requires_radiologist_review": True,
    }
    if region_kind == "heart":
        result["validation_note"] = (
            "heart-region proxy for the coronary arteries, not validated against reference Agatston scoring"
        )
    ct_path = _ct.prepare_ct(study_path, output_dir)
    vol = _ct.load_ct(ct_path)
    try:
        total = _ct.segment(ct_path, output_dir / "seg_total", "total", roi_subset=_HEART_ROIS, fast=False, **seg_kw)
        heart = _ct.require_mask(total, "heart", vol, resample=rs)
        if not heart.any():
            result.update(status="not_assessable", reason="heart not in field of view")
        else:
            # Contrast check on the heart's eroded core (blood pool ~30-60 HU without contrast).
            core = _ct.ndimage().binary_erosion(heart, iterations=2)
            blood_hu = float(np.median(vol.data[core if core.any() else heart]))
            result["heart_median_hu"] = round(blood_hu, 1)
            if blood_hu > float(opts.get("max_blood_hu", 150.0)):
                result.update(status="not_assessable", reason="contrast-enhanced scan: Agatston scoring requires non-contrast CT")
            else:
                if region_kind == "coronary":
                    cor = _ct.segment(
                        ct_path,
                        output_dir / "seg_coronary",
                        "coronary_arteries",
                        license_number=opts.get("license_number"),
                        **seg_kw,
                    )
                    region = _dilate_mm(_ct.require_mask(cor, "coronary_arteries", vol, resample=rs), vol, 2.0)
                    result["method"] = "TotalSegmentator coronary_arteries (upstream license key) dilated 2 mm"
                else:
                    region = _dilate_mm(heart, vol, float(opts.get("heart_margin_mm", 5.0)))
                    region &= ~_dilate_mm(_ct.require_mask(total, "aorta", vol, resample=rs), vol, 2.0)
                    bones = _ct.union((_ct.require_mask(total, b, vol, resample=rs) for b in _BONES), vol)
                    region &= ~_dilate_mm(bones, vol, 2.0)
                    result["method"] = "proxy: dilated heart minus aorta/bones (includes valve/annular calcium)"
                result.update(status="ok", **agatston(vol, region, float(opts.get("min_area_mm2", 1.0))))
    except _ct.MaskError as exc:
        result.update(status="not_assessable", reason=str(exc))

    path = output_dir / "cac.json"
    path.write_text(json.dumps(result, indent=2))
    result["output_path"] = str(path)
    return result
