"""common_technical_qa: DICOM header checks against a study order, via pydicom."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _find_dicom_file(study_path: Path) -> Path:
    import pydicom

    if not study_path.is_dir():
        return study_path
    for candidate in sorted(study_path.rglob("*")):
        if not candidate.is_file():
            continue
        try:
            pydicom.dcmread(str(candidate), stop_before_pixels=True)
        except pydicom.errors.InvalidDicomError:
            continue
        return candidate
    raise FileNotFoundError(f"no readable DICOM file found under {study_path}")


def run(study_path: Path | str, order: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read one DICOM file's headers and compare them against ``order``.

    ``order`` may contain ``modality``, ``body_part``, ``laterality`` (the
    expected values from the radiology order/worklist). Returns the read
    header fields plus an ``issues`` list (empty if nothing looks wrong).
    """
    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover - exercised when pydicom is absent
        raise RuntimeError("pydicom is not installed. Install with `pip install pydicom`.") from exc

    study_path = Path(study_path)
    dcm_path = _find_dicom_file(study_path)
    ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)

    modality = str(getattr(ds, "Modality", "") or "") or None
    body_part = str(getattr(ds, "BodyPartExamined", "") or "") or None
    laterality = str(getattr(ds, "Laterality", "") or getattr(ds, "ImageLaterality", "") or "") or None
    series_description = str(getattr(ds, "SeriesDescription", "") or "") or None

    order = order or {}
    issues: list[str] = []

    expected_modality = order.get("modality")
    if expected_modality:
        if not modality:
            issues.append("DICOM header is missing Modality")
        elif expected_modality.upper() != modality.upper():
            issues.append(f"modality mismatch: order expects {expected_modality!r}, DICOM header has {modality!r}")

    expected_body_part = order.get("body_part")
    if expected_body_part:
        if not body_part:
            issues.append("DICOM header is missing BodyPartExamined")
        elif expected_body_part.upper() != body_part.upper():
            issues.append(
                f"body part mismatch: order expects {expected_body_part!r}, DICOM header has {body_part!r}"
            )

    expected_laterality = order.get("laterality")
    if expected_laterality:
        if not laterality:
            issues.append("DICOM header is missing Laterality/ImageLaterality")
        elif expected_laterality.upper()[:1] != laterality.upper()[:1]:
            issues.append(
                f"laterality mismatch: order expects {expected_laterality!r}, DICOM header has {laterality!r}"
            )

    expected_terms = order.get("series_keywords") or []
    if expected_terms:
        desc = (series_description or "").upper()
        missing = [t for t in expected_terms if t.upper() not in desc]
        if missing:
            issues.append(f"SeriesDescription {series_description!r} lacks ordered-study terms {missing}")

    return {
        "dicom_file": str(dcm_path),
        "modality": modality,
        "body_part_examined": body_part,
        "laterality": laterality,
        "series_description": series_description,
        "issues": issues,
    }
