"""eco_technical_qa: ultrasound (US) technical QA from DICOM headers and pixels.

Rule-based, no learned model. For every readable DICOM in the study it checks:

- Modality is US and, if an order is given, body part / laterality / series
  keywords match (reusing ``common_technical_qa``'s comparison).
- Burned-in annotation flag (US images often carry PHI burned into pixels):
  ``BurnedInAnnotation=YES`` marks the case (``phi_risk``) and sets
  ``pixel_export_blocked`` so no pixel-derived output should leave the site.
- The folder is a single study (one StudyInstanceUID) and, with
  ``order["acquisition"]`` (``thyroid`` | ``a4c``), that some image matches
  the expected acquisition.
- Physical calibration (SequenceOfUltrasoundRegions or PixelSpacing), which
  any distance/size measurement depends on.
- Transducer and preset/protocol information (``order["preset_keywords"]``).
- Cine requirements (e.g. echocardiography needs a multi-frame loop with
  frame timing; ``order["require_cine"]`` or body part HEART).
- Simple image-quality flags: too dark, saturated, low contrast, mostly empty.

Low maturity: thresholds are heuristic and meant to surface items for human
review, not to grade studies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

DARK_MEAN = 20.0  # mean of non-background pixels on a 0-255 scale
LOW_CONTRAST_STD = 8.0
SATURATED_FRACTION = 0.05
MIN_CONTENT_FRACTION = 0.10


def _study_files(study_path: Path, max_files: int) -> list[Path]:
    import pydicom

    if not study_path.is_dir():
        return [study_path]
    files: list[Path] = []
    for candidate in sorted(study_path.rglob("*")):
        if not candidate.is_file():
            continue
        try:
            pydicom.dcmread(str(candidate), stop_before_pixels=True)
        except Exception:  # noqa: BLE001
            continue
        files.append(candidate)
        if len(files) >= max_files:
            break
    if not files:
        raise FileNotFoundError(f"no readable DICOM file found under {study_path}")
    return files


def image_quality_flags(pixels: Any, bits_stored: int | None = None) -> tuple[dict[str, float], list[str]]:
    """Heuristic quality metrics on a frame/cine array (any shape, last dim may be RGB)."""
    import numpy as np

    arr = np.asarray(pixels, dtype=np.float32)
    if arr.ndim >= 3 and arr.shape[-1] == 3:
        arr = arr.mean(axis=-1)
    peak = float(2 ** bits_stored - 1) if bits_stored and bits_stored > 8 else 255.0
    arr = arr * (255.0 / peak)
    content = arr > 2.0  # ultrasound sector background is ~black
    content_fraction = float(content.mean())
    values = arr[content] if content.any() else arr.ravel()
    metrics = {
        "content_fraction": round(content_fraction, 4),
        "mean": round(float(values.mean()), 2),
        "std": round(float(values.std()), 2),
        "saturated_fraction": round(float((arr >= 250).mean()), 4),
    }
    flags: list[str] = []
    if content_fraction < MIN_CONTENT_FRACTION:
        flags.append(f"mostly empty image ({content_fraction:.0%} non-background)")
    if metrics["mean"] < DARK_MEAN:
        flags.append(f"too dark (mean {metrics['mean']:.1f}/255): check gain")
    if metrics["std"] < LOW_CONTRAST_STD:
        flags.append(f"low contrast (std {metrics['std']:.1f}): check gain/dynamic range")
    if metrics["saturated_fraction"] > SATURATED_FRACTION:
        flags.append(f"saturated pixels {metrics['saturated_fraction']:.0%}: check gain")
    return metrics, flags


def _check_file(path: Path, order: dict[str, Any]) -> dict[str, Any]:
    import pydicom

    from ..adapters.eco_common import acquisition_problems, dicom_pixel_spacing_mm
    from . import technical_qa

    ds = pydicom.dcmread(str(path))
    issues: list[str] = []
    notes: list[str] = []

    header = technical_qa.run(path, order=order)
    issues.extend(header["issues"])
    modality = header["modality"]
    if not order.get("modality") and (modality or "").upper() != "US":
        issues.append(f"Modality is {modality!r}, expected 'US' for an ultrasound QA module")

    burned = str(getattr(ds, "BurnedInAnnotation", "") or "").upper()
    if burned == "YES":
        issues.append("BurnedInAnnotation=YES: pixels may contain PHI; pixel export blocked")
    elif not burned:
        notes.append("BurnedInAnnotation not set: verify pixel-level de-identification manually")

    spacing = dicom_pixel_spacing_mm(ds)
    if spacing is None:
        issues.append("no physical calibration (SequenceOfUltrasoundRegions/PixelSpacing): measurements not traceable")

    transducer = str(getattr(ds, "TransducerData", "") or getattr(ds, "TransducerType", "") or "") or None
    if not transducer:
        notes.append("transducer not recorded (TransducerData/TransducerType)")

    protocol = " ".join(
        str(getattr(ds, k, "") or "") for k in ("ProtocolName", "SeriesDescription", "StudyDescription")
    ).upper()
    missing_preset = [k for k in order.get("preset_keywords") or [] if k.upper() not in protocol]
    if missing_preset:
        issues.append(f"preset/protocol {protocol.strip()!r} lacks ordered terms {missing_preset}")

    n_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    frame_time = getattr(ds, "FrameTime", None)
    body_part = (header["body_part_examined"] or order.get("body_part") or "").upper()
    if n_frames > 1 and frame_time in (None, ""):
        issues.append(f"cine with {n_frames} frames but no FrameTime: temporal measurements not possible")

    quality: dict[str, Any] = {}
    if "PixelData" in ds:
        try:
            quality, qflags = image_quality_flags(ds.pixel_array, int(getattr(ds, "BitsStored", 8) or 8))
            issues.extend(qflags)
        except Exception as exc:  # noqa: BLE001 - compressed syntax without a decoder, etc.
            notes.append(f"pixel data not decoded ({type(exc).__name__}); image-quality flags skipped")
    else:
        notes.append("no PixelData: image-quality flags skipped")

    acquisition = order.get("acquisition")
    acq_problems = acquisition_problems(ds, acquisition) if acquisition else []

    return {
        "file": str(path),
        "study_instance_uid": str(getattr(ds, "StudyInstanceUID", "") or "") or None,
        "burned_in_annotation": burned or None,
        "acquisition_problems": acq_problems,
        "modality": modality,
        "body_part_examined": header["body_part_examined"],
        "laterality": header["laterality"],
        "series_description": header["series_description"],
        "transducer": transducer,
        "pixel_spacing_mm": list(spacing) if spacing else None,
        "number_of_frames": n_frames,
        "frame_time_ms": float(frame_time) if frame_time not in (None, "") else None,
        "is_cardiac": body_part in ("HEART", "CHEST_HEART") or "ECHO" in protocol,
        "quality": quality,
        "issues": issues,
        "notes": notes,
    }


def run(study_path: Path | str, order: dict[str, Any] | None = None, max_files: int = 200) -> dict[str, Any]:
    """Check every readable DICOM in an ultrasound study.

    ``order`` (optional) may contain ``modality``, ``body_part``,
    ``laterality``, ``series_keywords``, ``preset_keywords``,
    ``require_cine`` (bool) and ``acquisition`` (``thyroid`` | ``a4c``). Returns per-file results and a flat ``issues``
    list prefixed with the file name.
    """
    try:
        import pydicom  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pydicom is not installed. Install with `pip install pydicom`.") from exc

    study_path = Path(study_path)
    order = order or {}
    files = _study_files(study_path, max_files)
    per_file = [_check_file(f, order) for f in files]

    issues = [f"{Path(r['file']).name}: {i}" for r in per_file for i in r["issues"]]
    require_cine = order.get("require_cine")
    if require_cine is None:
        require_cine = any(r["is_cardiac"] for r in per_file)
    if require_cine and not any(r["number_of_frames"] > 1 for r in per_file):
        issues.append("study requires a cine loop (echocardiography) but only single frames were found")
    studies = {r["study_instance_uid"] for r in per_file if r["study_instance_uid"]}
    if len(studies) > 1:
        issues.append(f"folder mixes {len(studies)} studies (StudyInstanceUID): one study per case expected")
    acquisition = order.get("acquisition")
    if acquisition and all(r["acquisition_problems"] for r in per_file):
        issues.append(f"no image matches the expected {acquisition} acquisition: "
                      + "; ".join(per_file[0]["acquisition_problems"]))
    phi_risk = any(r["burned_in_annotation"] == "YES" for r in per_file)
    lateralities = {r["laterality"].upper()[:1] for r in per_file if r["laterality"] and r["laterality"].upper()[:1] != "B"}
    if len(lateralities) > 1:
        issues.append(f"inconsistent laterality across images: {sorted(lateralities)}")

    return {
        "n_files": len(per_file),
        "n_studies": len(studies),
        "phi_risk": phi_risk,
        "pixel_export_blocked": phi_risk,
        "files": per_file,
        "issues": issues,
        "order_provided": bool(order),
    }
