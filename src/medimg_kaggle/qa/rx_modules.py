"""RX (plain radiograph) P2 QA modules: tubes/lines, fracture, bone age, Cobb,
leg length, knee KL and pediatric acetabular index.

Each ``run_*`` function takes ``(study_path, **opts)`` like the other module
implementations (``output_dir`` and ``order`` come from the Kaggle runner) and
returns a JSON-serialisable dict with an ``issues`` list of QA flags. These are
research/QA support outputs only: every result needs radiologist review.

Landmark-based modules (Cobb, leg length, acetabular index) take landmarks from,
in order: ``opts["landmarks"]``; a sidecar JSON next to the input
(``<name>.landmarks.json``, or ``landmarks.json`` inside a DICOM directory);
otherwise a landmark model (``checkpoint=``/``model=``/``predict=``).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Callable

from ..adapters import rx_models
from . import rx_measurements as geo

DISCLAIMER = "Research/QA support only, not a medical device: requires radiologist review."


def _output_dir(opts: dict[str, Any], prefix: str) -> Path:
    out = opts.pop("output_dir", None)
    return Path(out) if out else Path(tempfile.mkdtemp(prefix=f"{prefix}_"))


def _finish(module_id: str, output_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    result = {"module": module_id, **result, "disclaimer": DISCLAIMER}
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{module_id}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    result["output_path"] = str(path)
    return result


# --------------------------------------------------------------------------
# Classifier / detector modules
# --------------------------------------------------------------------------


def run_tubes_lines(study_path: Path, **opts: Any) -> dict[str, Any]:
    opts.pop("order", None)
    output_dir = _output_dir(opts, "rx_tubes_lines")
    threshold = float(opts.pop("threshold", 0.5))
    res = rx_models.TubesLinesAdapter().run(study_path, output_dir, **opts)
    probs = res.metadata["probabilities"]
    issues = []
    for device in ("ETT", "NGT", "CVC"):
        abnormal = probs.get(f"{device} - Abnormal", 0.0)
        borderline = probs.get(f"{device} - Borderline", 0.0)
        if abnormal >= threshold:
            issues.append(f"{device} possible malposition (p={abnormal:.2f})")
        elif borderline >= threshold:
            issues.append(f"{device} borderline position (p={borderline:.2f})")
    if probs.get("NGT - Incompletely Imaged", 0.0) >= threshold:
        issues.append("NGT incompletely imaged: tip not visible")
    present = {d: max(v for k, v in probs.items() if k.startswith(d)) >= threshold for d in ("ETT", "NGT", "CVC")}
    present["Swan Ganz"] = probs.get("Swan Ganz Catheter Present", 0.0) >= threshold
    return _finish("rx_tubes_lines", output_dir, {**res.metadata, "devices_detected": present, "issues": issues})


def run_fracture(study_path: Path, **opts: Any) -> dict[str, Any]:
    opts.pop("order", None)
    output_dir = _output_dir(opts, "rx_fracture")
    labels = set(opts.pop("fracture_labels", None) or {"fracture"})
    res = rx_models.FractureYoloAdapter().run(study_path, output_dir, **opts)
    fractures = [d for d in res.metadata["detections"] if d["label"] in labels]
    issues = [f"suspected fracture (conf={d['confidence']:.2f}) at box {d['box_xyxy']}" for d in fractures]
    return _finish(
        "rx_fracture", output_dir, {**res.metadata, "fracture_suspected": bool(fractures), "issues": issues}
    )


def _chronological_age_months(order: dict[str, Any] | None, opts: dict[str, Any]) -> float | None:
    for src in (opts, order or {}):
        if src.get("age_months") is not None:
            return float(src["age_months"])
        if src.get("age_years") is not None:
            return float(src["age_years"]) * 12.0
    return None


def run_bone_age(study_path: Path, **opts: Any) -> dict[str, Any]:
    order = opts.pop("order", None) or {}
    output_dir = _output_dir(opts, "rx_bone_age")
    if not opts.get("sex") and order.get("patient_sex"):
        opts["sex"] = order["patient_sex"]
    chrono = _chronological_age_months(order, opts)
    opts.pop("age_months", None)
    opts.pop("age_years", None)
    tolerance = float(opts.pop("tolerance_months", 24.0))
    res = rx_models.BoneAgeAdapter().run(study_path, output_dir, **opts)
    result = {**res.metadata, "chronological_age_months": chrono, "issues": []}
    if chrono is not None:
        delta = res.metadata["bone_age_months"] - chrono
        result["delta_months"] = round(delta, 1)
        if abs(delta) > tolerance:
            word = "advanced" if delta > 0 else "delayed"
            result["issues"].append(f"bone age {word} by {abs(delta):.0f} months (tolerance {tolerance:.0f})")
    return _finish("rx_bone_age", output_dir, result)


def run_knee_kl(study_path: Path, **opts: Any) -> dict[str, Any]:
    opts.pop("order", None)
    output_dir = _output_dir(opts, "rx_knee_kl")
    res = rx_models.KneeKLAdapter().run(study_path, output_dir, **opts)
    grade = res.metadata["kl_grade"]
    issues = [f"radiographic osteoarthritis: KL grade {grade}"] if grade >= 2 else []
    return _finish("rx_knee_kl", output_dir, {**res.metadata, "osteoarthritis": grade >= 2, "issues": issues})


# --------------------------------------------------------------------------
# Landmark-based measurement modules
# --------------------------------------------------------------------------


def find_landmark_sidecar(study_path: Path) -> Path | None:
    study_path = Path(study_path)
    candidates = []
    if study_path.is_dir():
        candidates.append(study_path / "landmarks.json")
        candidates.append(study_path.parent / f"{study_path.name}.landmarks.json")
    else:
        candidates.append(study_path.parent / f"{study_path.name.split('.')[0]}.landmarks.json")
    return next((c for c in candidates if c.exists()), None)


def _header_spacing(study_path: Path, accept_estimated_magnification: bool) -> dict[str, Any]:
    try:
        img = rx_models.load_rx_image(study_path, accept_estimated_magnification)
    except Exception:  # noqa: BLE001 - spacing is optional for sidecar-based runs
        return {}
    return {
        "pixel_spacing_mm": list(img.pixel_spacing_mm) if img.pixel_spacing_mm else None,
        "spacing_source": img.spacing_source,
        "uncalibrated_spacing_mm": list(img.uncalibrated_spacing_mm) if img.uncalibrated_spacing_mm else None,
        "uncalibrated_spacing_source": img.uncalibrated_spacing_source,
    }


def _landmarks(model_id: str, study_path: Path, output_dir: Path, names: list[str] | None,
               opts: dict[str, Any]) -> tuple[Any, dict[str, Any], str]:
    """Return ``(landmarks, spacing_info, source)``.

    ``spacing_info["pixel_spacing_mm"]`` is set only for a *calibrated*
    patient-plane spacing: explicit ``pixel_spacing_mm`` (opts or sidecar,
    declared calibrated by the caller, e.g. from a calibration marker) or a
    DICOM spacing that :func:`rx_models._spacing` accepts as calibrated.
    """
    explicit = opts.pop("pixel_spacing_mm", None)
    accept_mag = bool(opts.get("accept_estimated_magnification"))
    if opts.get("landmarks") is not None:
        data, source = {"landmarks": opts.pop("landmarks")}, "opts"
    else:
        sidecar = find_landmark_sidecar(study_path)
        if sidecar is not None:
            data, source = json.loads(sidecar.read_text(encoding="utf-8")), "sidecar"  # file name withheld (may identify the case)
        else:
            res = rx_models.LandmarkAdapter(model_id).run(study_path, output_dir, names=names, **opts)
            data, source = res.metadata, res.metadata["weights"]
    if explicit is None and source.startswith("sidecar"):
        explicit = data.get("pixel_spacing_mm")  # annotator-declared calibrated spacing
    if explicit is not None:
        info = {"pixel_spacing_mm": [float(v) for v in explicit], "spacing_source": "explicit calibrated spacing"}
    elif "image_shape" in data:  # model output already carries the header classification
        info = {k: data.get(k) for k in ("pixel_spacing_mm", "spacing_source", "uncalibrated_spacing_mm",
                                          "uncalibrated_spacing_source")}
    else:
        info = _header_spacing(study_path, accept_mag)
    return data.get("landmarks", data.get("vertebrae")), info, source


def run_cobb(study_path: Path, **opts: Any) -> dict[str, Any]:
    opts.pop("order", None)
    output_dir = _output_dir(opts, "rx_cobb")
    threshold = float(opts.pop("threshold_deg", 10.0))
    levels = opts.pop("levels", None)
    n_vertebrae = int(opts.pop("n_vertebrae", 17))
    if "landmarks" not in opts and "vertebrae" in opts:
        opts["landmarks"] = opts.pop("vertebrae")
    names = [f"v{v}_{c}" for v in range(n_vertebrae) for c in ("tl", "tr", "bl", "br")]
    lm, _spacing_info, source = _landmarks("cobb_angle_rx", study_path, output_dir, None, opts)
    if isinstance(lm, dict):  # named model output -> ordered corner list
        lm = [lm[n] for n in names]
    if lm and not isinstance(lm[0][0], (list, tuple)):  # flat list of 4N points
        lm = [lm[i:i + 4] for i in range(0, len(lm), 4)]
    result = geo.cobb_angle(lm, levels)
    issues = []
    if result["cobb_angle_deg"] >= threshold:
        issues.append(
            f"scoliosis: Cobb {result['cobb_angle_deg']}° {result['upper_end_vertebra']}-"
            f"{result['lower_end_vertebra']} ({result['severity']})"
        )
    return _finish("rx_cobb", output_dir, {**result, "landmark_source": source, "issues": issues})


def run_leg_length(study_path: Path, **opts: Any) -> dict[str, Any]:
    opts.pop("order", None)
    output_dir = _output_dir(opts, "rx_leg_length")
    threshold = float(opts.pop("threshold_mm", 20.0))
    lm, info, source = _landmarks("leg_length_rx", study_path, output_dir, geo.LEG_LANDMARKS, opts)
    spacing = info.get("pixel_spacing_mm")
    result = geo.leg_length(lm, spacing, threshold)
    issues = []
    if result["flag"]:
        issues.append(
            f"leg length discrepancy {result['discrepancy']} mm ({result['shorter_side']} shorter, "
            f"threshold {threshold:.0f} mm)"
        )
    if spacing:
        result["assessment"] = "assessed"
    else:
        result["assessment"] = "not_assessable"
        why = (f"only uncalibrated spacing ({info['uncalibrated_spacing_source']})"
               if info.get("uncalibrated_spacing_mm") else "no pixel spacing")
        result["not_assessable_reason"] = (
            f"{why}: no valid patient-plane calibration, lengths in pixels and mm threshold not applied"
        )
        issues.append(f"not_assessable: {result['not_assessable_reason']}")
    result.update({**info, "landmark_source": source, "issues": issues})
    return _finish("rx_leg_length", output_dir, result)


def run_ped_acetabular(study_path: Path, **opts: Any) -> dict[str, Any]:
    opts.pop("order", None)
    output_dir = _output_dir(opts, "rx_ped_acetabular")
    threshold = float(opts.pop("threshold_deg", 30.0))
    lm, _spacing_info, source = _landmarks("ped_acetabular_rx", study_path, output_dir, geo.HIP_LANDMARKS, opts)
    result = geo.acetabular_index(lm, threshold)
    issues = [
        f"{side} acetabular index {result[f'acetabular_index_{side}_deg']}° > {threshold:.0f}° (possible dysplasia)"
        for side in ("right", "left")
        if result[f"flag_{side}"]
    ]
    return _finish("rx_ped_acetabular", output_dir, {**result, "landmark_source": source, "issues": issues})


#: module id -> implementation, merged into modules._IMPLEMENTATIONS.
RX_IMPLEMENTATIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "rx_tubes_lines": run_tubes_lines,
    "rx_fracture": run_fracture,
    "rx_bone_age": run_bone_age,
    "rx_cobb": run_cobb,
    "rx_leg_length": run_leg_length,
    "rx_knee_kl": run_knee_kl,
    "rx_ped_acetabular": run_ped_acetabular,
}
