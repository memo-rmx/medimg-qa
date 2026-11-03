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
    issues = []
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
    ]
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


def run_ms_lesions(study_path: Path | str, output_dir: Path | str | None = None, **opts: Any) -> dict[str, Any]:
    from ..adapters.rm_ms_lesions import LstAiAdapter

    prior_count = opts.pop("prior_lesion_count", None)
    opts.pop("order", None)
    out = _output_dir(output_dir, "rm_ms_lesions_")
    result = LstAiAdapter().run(Path(study_path), out, **opts)
    md = result.metadata
    issues = []
    if prior_count is not None and md["lesion_count"] > int(prior_count):
        issues.append({
            "type": "lesion_count_increase",
            "message": f"Recuento de lesiones {md['lesion_count']} > previo {prior_count}: "
                       f"revisar posibles lesiones nuevas (requiere comparación registrada).",
        })
    return {
        "outputs": md["outputs"],
        "lesion_count": md["lesion_count"],
        "total_volume_ml": md["total_volume_ml"],
        "by_location": md.get("by_location"),
        "issues": issues,
        "review_required": True,
        "disclaimer": DISCLAIMER,
        "metadata": md,
    }
