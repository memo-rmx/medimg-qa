"""RM (MRI) QA / second-opinion SUPPORT modules.

Research-only decision support, NOT a medical device: every output must be
reviewed by a radiologist. Flags below are review prompts, not diagnoses, and
all thresholds are configurable heuristics, not validated cut-offs.

Results never contain input/sequence paths, intermediate files or DICOM
UIDs: output files are reported by name, relative to ``output_dir``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

DISCLAIMER = "Apoyo para investigación/QA; requiere revisión por radiólogo. No es un dispositivo médico."

#: SynthSeg QC score below which a structure group is flagged for review.
#: Default 0.65 follows the SynthSeg 2.0 QC guidance; configurable.
DEFAULT_QC_THRESHOLD = 0.65


def _study_identity_issues(md: dict[str, Any]) -> list[dict[str, Any]]:
    """Review prompt when the same-study origin of a multi-sequence input is not (fully) verified."""
    if md.get("study_uid_check") not in ("unverified", "partial"):
        return []
    return [{
        "type": "study_identity_unverified",
        "status": md["study_uid_check"],
        "message": "No se pudo verificar (StudyInstanceUID ausente) que todas las secuencias sean del mismo "
                   "estudio: confirmar antes de usar el resultado.",
    }]


def _output_dir(output_dir: Path | str | None, prefix: str) -> Path:
    return Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix=prefix))


def _paired_asymmetry(volumes_mm3: dict[str, float]) -> dict[str, float]:
    """|L-R| / mean(L, R) for every 'left X' / 'right X' structure pair."""
    out: dict[str, float] = {}
    lower = {k.strip().lower(): v for k, v in volumes_mm3.items()}
    for name, left in lower.items():
        if not name.startswith("left "):
            continue
        base = name[len("left "):]
        right = lower.get("right " + base)
        if right is None:
            continue
        mean = (left + right) / 2.0
        if mean > 0:
            out[base] = round(abs(left - right) / mean, 4)
    return out


def summarize_synthseg(
    volumes_mm3: dict[str, float],
    qc_scores: dict[str, float],
    qc_threshold: float = DEFAULT_QC_THRESHOLD,
    asymmetry_threshold: float = 0.15,
) -> dict[str, Any]:
    """Volumes in cm3, % of intracranial volume, QC and asymmetry review flags."""
    volumes_cm3 = {k: round(v / 1000.0, 3) for k, v in volumes_mm3.items()}
    icv = next((v for k, v in volumes_mm3.items() if k.strip().lower() == "total intracranial"), None)
    fractions = (
        {k: round(100.0 * v / icv, 3) for k, v in volumes_mm3.items() if k.strip().lower() != "total intracranial"}
        if icv
        else {}
    )
    asymmetry = _paired_asymmetry(volumes_mm3)
    issues = []
    for group, score in qc_scores.items():
        if score < qc_threshold:
            issues.append({
                "type": "segmentation_qc_low",
                "structure_group": group,
                "score": score,
                "message": f"QC SynthSeg bajo ({score:.2f} < {qc_threshold}) en '{group}': revisar segmentación/calidad de imagen.",
            })
    for base, idx in asymmetry.items():
        if idx > asymmetry_threshold:
            issues.append({
                "type": "volume_asymmetry",
                "structure": base,
                "asymmetry_index": idx,
                "message": f"Asimetría izquierda/derecha de '{base}' = {idx:.0%} (> {asymmetry_threshold:.0%}): revisar.",
            })
    return {
        "volumes_cm3": volumes_cm3,
        "icv_cm3": round(icv / 1000.0, 3) if icv else None,
        "percent_icv": fractions,
        "asymmetry_index": asymmetry,
        "qc_scores": qc_scores,
        "qc_threshold": qc_threshold,
        "issues": issues,
        "review_required": True,
        "disclaimer": DISCLAIMER,
    }


def run_synthseg_volumetry(study_path: Path | str, output_dir: Path | str | None = None, **opts: Any) -> dict[str, Any]:
    from ..adapters.rm_synthseg import SynthSegAdapter

    qc_threshold = float(opts.pop("qc_threshold", DEFAULT_QC_THRESHOLD))
    asym = float(opts.pop("asymmetry_threshold", 0.15))
    opts.pop("order", None)
    out = _output_dir(output_dir, "rm_synthseg_")
    result = SynthSegAdapter().run(Path(study_path), out, **opts)
    summary = summarize_synthseg(result.metadata["volumes_mm3"], result.metadata["qc_scores"], qc_threshold, asym)
    return {"outputs": result.metadata["outputs"], **summary, "metadata": result.metadata}


def run_brain_tumor(study_path: Path | str, output_dir: Path | str | None = None, **opts: Any) -> dict[str, Any]:
    from ..adapters.rm_brain_tumor import BrainTumorAdapter

    opts.pop("order", None)
    out = _output_dir(output_dir, "rm_brain_tumor_")
    result = BrainTumorAdapter().run(Path(study_path), out, **opts)
    vols = result.metadata["volumes_cm3"]
    issues = _study_identity_issues(result.metadata)
    if vols["whole_tumor"] > 0:
        issues.append({
            "type": "tumor_detected",
            "message": f"Segmentación de tumor: volumen total {vols['whole_tumor']} cm3 "
                       f"(núcleo {vols['tumor_core']}, realce {vols['enhancing_tumor']}). Revisar.",
        })
    return {
        "outputs": result.metadata["outputs"],
        "volumes_cm3": vols,
        "issues": issues,
        "review_required": True,
        "disclaimer": DISCLAIMER,
        "metadata": result.metadata,
    }


def run_prostate_pirads(study_path: Path | str, output_dir: Path | str | None = None, **opts: Any) -> dict[str, Any]:
    """PI-CAI csPCa likelihood as PI-RADS *support*: never a PI-RADS score itself."""
    from ..adapters.rm_prostate import PicaiBaselineAdapter

    review_threshold = float(opts.pop("review_threshold", 0.5))
    opts.pop("order", None)
    out = _output_dir(output_dir, "rm_prostate_")
    result = PicaiBaselineAdapter().run(Path(study_path), out, **opts)
    md = result.metadata
    issues = [
        {
            "type": "suspicious_lesion",
            "lesion_id": les["lesion_id"],
            "likelihood": les["likelihood"],
            "message": f"Lesión candidata {les['lesion_id']} con probabilidad csPCa {les['likelihood']:.2f} "
                       f"(>= {review_threshold}, umbral no calibrado): contrastar con la lectura PI-RADS.",
        }
        for les in md["lesions"]
        if les["likelihood"] >= review_threshold
    ] + _study_identity_issues(md)
    return {
        "outputs": md["outputs"],
        "case_likelihood": md["case_likelihood"],
        "lesions": md["lesions"],
        "review_threshold": review_threshold,
        "issues": issues,
        "note": "Probabilidad de cáncer clínicamente significativo (ISUP>=2) del modelo PI-CAI; no es una categoría PI-RADS.",
        "review_required": True,
        "disclaimer": DISCLAIMER,
        "metadata": md,
    }


def ms_prior_comparison(current_count: int, prior_count: Any, identity: Any, prior_identity: Any) -> dict[str, Any]:
    """Compare lesion counts only for the same patient and a different (prior) study.

    ``identity`` / ``prior_identity`` are ``identity`` blocks of the common
    contract (``{"patient_pseudo_id", "study_pseudo_id"}``, pseudonymised).
    Returns ``{"status": "computed", ...}`` or ``{"status": "rejected", "reason"}``
    (no change is computed when rejected; reasons never quote identifiers).
    """
    from ..adapters.rm_common import check_prior_identity

    check = check_prior_identity(identity, prior_identity)
    if check["status"] != "verified":
        return {"status": "rejected", "reason": check["reason"]}
    try:
        prior = int(prior_count)
    except (TypeError, ValueError):
        return {"status": "rejected", "reason": "prior_lesion_count is not an integer"}
    if prior < 0:
        return {"status": "rejected", "reason": "prior_lesion_count is negative"}
    return {
        "status": "computed",
        "identity": "verified",
        "prior_lesion_count": prior,
        "lesion_count_change": int(current_count) - prior,
    }


def run_ms_lesions(study_path: Path | str, output_dir: Path | str | None = None, **opts: Any) -> dict[str, Any]:
    """LST-AI lesion count/volume/location (+ optional follow-up against a prior count).

    ``prior_lesion_count`` is only used together with ``prior_identity`` and
    ``identity`` (see ``ms_prior_comparison``).
    """
    from ..adapters.rm_ms_lesions import LstAiAdapter

    prior_count = opts.pop("prior_lesion_count", None)
    prior_identity = opts.pop("prior_identity", None)
    identity = opts.pop("identity", None)
    opts.pop("order", None)
    out = _output_dir(output_dir, "rm_ms_lesions_")
    result = LstAiAdapter().run(Path(study_path), out, **opts)
    md = result.metadata
    issues = _study_identity_issues(md)
    prior_comparison = None
    if prior_count is not None or prior_identity is not None:
        prior_comparison = ms_prior_comparison(md["lesion_count"], prior_count, identity, prior_identity)
        if prior_comparison["status"] == "rejected":
            issues.append({
                "type": "prior_comparison_rejected",
                "message": f"Comparación con el estudio previo rechazada ({prior_comparison['reason']}): "
                           "no se calculan lesiones nuevas ni cambio de recuento.",
            })
        elif prior_comparison["lesion_count_change"] > 0:
            issues.append({
                "type": "lesion_count_increase",
                "message": f"Recuento de lesiones {md['lesion_count']} > previo "
                           f"{prior_comparison['prior_lesion_count']}: revisar posibles lesiones nuevas "
                           "(requiere comparación registrada).",
            })
    return {
        "outputs": md["outputs"],
        "lesion_count": md["lesion_count"],
        "total_volume_ml": md["total_volume_ml"],
        "by_location": md.get("by_location"),
        "prior_comparison": prior_comparison,
        "issues": issues,
        "review_required": True,
        "disclaimer": DISCLAIMER,
        "metadata": md,
    }
