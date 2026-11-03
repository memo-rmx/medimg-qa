"""common_technical_qa: DICOM header checks against a study order, via pydicom.

Reads the headers (``stop_before_pixels``) of **every** readable DICOM file
under the study path, groups them by series, and checks each instance
against the order. Study-level checks:

  - every instance's Modality / BodyPartExamined / Laterality against the order
    (one issue per distinct mismatching value, with the instance count);
  - missing headers in any instance (when the order asks for that field);
  - ordered series keywords: each keyword must appear in at least one
    SeriesDescription of the study;
  - consistency: several StudyInstanceUIDs or several Modalities in one study
    are reported even without an order.

When no order is given, ``order_compared`` is False so callers can tell that
no comparison against the order ran (the header summary is still returned).

Export contract (``qa/contract.py``): StudyInstanceUID, SeriesInstanceUID,
PatientID and file paths are **pseudonymized** before they leave this module
(``st-``/``se-``/``pt-``/``file-`` + keyed HMAC); issue texts never quote
them. The result carries an ``identity`` block (``patient_pseudo_id``,
``study_pseudo_id``) usable directly by ``common_prior_comparison``.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .contract import pseudo_key_mode, pseudonymize


def _str(ds: Any, *names: str) -> str | None:
    for name in names:
        value = getattr(ds, name, None)
        if value not in (None, ""):
            text = str(value).strip()
            if text:
                return text
    return None


def _iter_dicom_headers(study_path: Path, max_files: int | None = None):
    import pydicom

    candidates = [study_path] if not study_path.is_dir() else sorted(p for p in study_path.rglob("*") if p.is_file())
    count = 0
    for candidate in candidates:
        try:
            ds = pydicom.dcmread(str(candidate), stop_before_pixels=True)
        except Exception:
            continue
        yield candidate, ds
        count += 1
        if max_files is not None and count >= max_files:
            break


def _instance_record(path: Path, ds: Any) -> dict[str, Any]:
    return {
        "file": str(path),
        "patient_id": _str(ds, "PatientID"),
        "study_uid": _str(ds, "StudyInstanceUID"),
        "series_uid": _str(ds, "SeriesInstanceUID"),
        "series_number": _str(ds, "SeriesNumber"),
        "modality": _str(ds, "Modality"),
        "body_part": _str(ds, "BodyPartExamined"),
        "laterality": _str(ds, "Laterality", "ImageLaterality"),
        "series_description": _str(ds, "SeriesDescription"),
    }


def _check_field(
    records: list[dict[str, Any]],
    field: str,
    expected: str | None,
    label: str,
    header_name: str,
    compare,
) -> list[str]:
    if not expected:
        return []
    issues: list[str] = []
    missing = sum(1 for r in records if not r[field])
    if missing:
        issues.append(f"DICOM header is missing {header_name} in {missing}/{len(records)} instance(s)")
    wrong = Counter(r[field] for r in records if r[field] and not compare(expected, r[field]))
    for value, n in sorted(wrong.items()):
        issues.append(
            f"{label} mismatch: order expects {expected!r}, DICOM header has {value!r} in {n}/{len(records)} instance(s)"
        )
    return issues


def run(study_path: Path | str, order: dict[str, Any] | None = None, max_files: int | None = None) -> dict[str, Any]:
    """Read all DICOM headers of a study and compare them against ``order``.

    ``order`` may contain ``modality``, ``body_part``, ``laterality`` and
    ``series_keywords`` (expected values from the radiology order/worklist).
    ``max_files`` optionally caps how many instances are read (default: all).
    """
    try:
        import pydicom  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised when pydicom is absent
        raise RuntimeError("pydicom is not installed. Install with `pip install pydicom`.") from exc

    study_path = Path(study_path)
    records = [_instance_record(p, ds) for p, ds in _iter_dicom_headers(study_path, max_files)]
    if not records:
        raise FileNotFoundError(f"no readable DICOM file found under {study_path}")

    series: dict[str, dict[str, Any]] = {}
    for r in records:
        key = r["series_uid"] or f"(no SeriesInstanceUID) {Path(r['file']).parent}"
        s = series.setdefault(
            key,
            {
                "series_pseudo_id": pseudonymize(key, "se"),
                "series_number": r["series_number"],
                "series_description": r["series_description"],
                "modality": r["modality"],
                "body_part": r["body_part"],
                "lateralities": set(),
                "n_instances": 0,
            },
        )
        s["n_instances"] += 1
        if r["laterality"]:
            s["lateralities"].add(r["laterality"])
    series_list = [{**s, "lateralities": sorted(s["lateralities"])} for s in series.values()]

    order = order or {}
    issues: list[str] = []
    issues += _check_field(records, "modality", order.get("modality"), "modality", "Modality",
                           lambda e, v: e.upper() == v.upper())
    issues += _check_field(records, "body_part", order.get("body_part"), "body part", "BodyPartExamined",
                           lambda e, v: e.upper() == v.upper())
    issues += _check_field(records, "laterality", order.get("laterality"), "laterality", "Laterality/ImageLaterality",
                           lambda e, v: e.upper()[:1] == v.upper()[:1])

    expected_terms = order.get("series_keywords") or []
    if expected_terms:
        descs = [(s["series_description"] or "").upper() for s in series_list]
        missing_terms = [t for t in expected_terms if not any(t.upper() in d for d in descs)]
        if missing_terms:
            shown = sorted({s["series_description"] or "" for s in series_list})
            issues.append(f"no SeriesDescription in the study ({shown}) contains ordered-study terms {missing_terms}")

    study_uids = sorted({r["study_uid"] for r in records if r["study_uid"]})
    if len(study_uids) > 1:
        issues.append(f"study path mixes {len(study_uids)} StudyInstanceUIDs; expected a single study")
    modalities = sorted({r["modality"] for r in records if r["modality"]})
    if len(modalities) > 1:
        issues.append(f"study mixes modalities {modalities}")

    first = records[0]
    base = study_path if study_path.is_dir() else study_path.parent
    lateralities = sorted({r["laterality"] for r in records if r["laterality"]})
    patient_ids = sorted({r["patient_id"] for r in records if r["patient_id"]})
    if len(patient_ids) > 1:
        issues.append(f"study path mixes {len(patient_ids)} PatientIDs; expected a single patient")

    def _file_pseudo(path_str: str) -> str | None:
        p = Path(path_str)
        try:
            rel = p.relative_to(base)
        except ValueError:
            rel = p
        return pseudonymize(rel.as_posix(), "file")

    return {
        # First-instance fields kept for backward compatibility (path pseudonymized).
        "dicom_file": _file_pseudo(first["file"]),
        "modality": first["modality"],
        "body_part_examined": first["body_part"],
        "laterality": first["laterality"],
        "series_description": first["series_description"],
        # Common identity contract (pseudonymized; None when the header is absent/ambiguous).
        "identity": {
            "patient_pseudo_id": pseudonymize(patient_ids[0], "pt") if len(patient_ids) == 1 else None,
            "study_pseudo_id": pseudonymize(study_uids[0], "st") if len(study_uids) == 1 else None,
        },
        "pseudonymization": {"method": "hmac-sha256", "key": pseudo_key_mode()},
        # Study-wide aggregation.
        "n_instances": len(records),
        "n_series": len(series_list),
        "study_pseudo_ids": [pseudonymize(u, "st") for u in study_uids],
        "modalities": modalities,
        "body_parts": sorted({r["body_part"] for r in records if r["body_part"]}),
        "lateralities": lateralities,
        "series": series_list,
        "order_compared": bool(order),
        "issues": issues,
    }
