"""Template Kaggle kernel script.

`medimg-kaggle generate-job` copies this file into a job directory and fills
in MODEL_ID / DATASET_SLUG below. It can also be run standalone (e.g. for a
local smoke test) by overriding those two constants via environment
variables, so it stays a normal, importable/testable Python module.

On Kaggle, it reads every NIfTI file and DICOM directory under
/kaggle/input/<DATASET_SLUG>, runs the configured model adapter on each, and
writes outputs plus a manifest.json under /kaggle/working/outputs.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

# --- filled in by `medimg-kaggle generate-job` ---
MODEL_ID = os.environ.get("MEDIMG_MODEL_ID", "totalsegmentator")
DATASET_SLUG = os.environ.get("MEDIMG_DATASET", "REPLACE_WITH_DATASET_SLUG")
# If set, run a QA module (models/modules.yaml) instead of a raw model adapter,
# routing inputs by DICOM Modality and skipping mismatches.
MODULE_ID = os.environ.get("MEDIMG_MODULE_ID", "")
# ---------------------------------------------------

# Upstream inference deps installed at kernel start (needs enable_internet).
PIP_REQUIREMENTS = {
    "totalsegmentator": ["TotalSegmentator"],
    "tc_organ_volumes": ["TotalSegmentator"],
    "rx_chest": ["torchxrayvision"],
    "common_technical_qa": ["pydicom"],
    # RM: SynthSeg (TF) needs FreeSurfer's mri_synthseg or a SynthSeg clone, not pip.
    "rm_synthseg_volumetry": ["nibabel", "SimpleITK"],
    "rm_brain_tumor": ["monai", "nibabel", "SimpleITK"],
    "rm_prostate_pirads": ["picai_prep", "picai_baseline", "report_guided_annotation", "SimpleITK", "nnunet", "scipy"],
    "rm_ms_lesions": ["lst-ai", "nibabel", "scipy", "SimpleITK"],
}

#: Modules whose case is a study directory holding one image per MRI sequence
#: directly inside it (each folder = one case; sub-folders are separate cases).
STUDY_DIR_MODULES = {"rm_brain_tumor", "rm_prostate_pirads", "rm_ms_lesions"}

KAGGLE_INPUT_ROOT = Path("/kaggle/input")
KAGGLE_OUTPUT_ROOT = Path("/kaggle/working/outputs")

NIFTI_SUFFIXES = (".nii.gz", ".nii")


def find_inputs(dataset_dir: Path) -> list[Path]:
    """Return NIfTI files and DICOM directories (leaf dirs holding .dcm files)."""
    inputs: list[Path] = []
    seen_dicom_dirs: set[Path] = set()
    for path in sorted(dataset_dir.rglob("*")):
        if path.is_file() and path.name.endswith(NIFTI_SUFFIXES):
            inputs.append(path)
        elif path.is_file() and path.suffix.lower() == ".dcm":
            if path.parent not in seen_dicom_dirs:
                seen_dicom_dirs.add(path.parent)
                inputs.append(path.parent)
    return inputs


def input_modality(path: Path) -> str | None:
    """DICOM Modality of a DICOM dir/file input; None for NIfTI or unreadable."""
    try:
        import pydicom
    except ImportError:
        return None
    f = next(iter(sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".dcm")), None) if path.is_dir() else path
    if f is None or f.suffix.lower() != ".dcm":
        return None
    try:
        return str(pydicom.dcmread(f, stop_before_pixels=True).get("Modality", "")) or None
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    reqs = PIP_REQUIREMENTS.get(MODULE_ID or MODEL_ID, [])
    if reqs and os.environ.get("MEDIMG_SKIP_PIP") != "1":
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *reqs])
    from medimg_kaggle.adapters import get_adapter

    dataset_dir = KAGGLE_INPUT_ROOT / DATASET_SLUG
    if not dataset_dir.exists():
        print(f"dataset directory not found: {dataset_dir}", file=sys.stderr)
        return 1

    KAGGLE_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if MODULE_ID:
        from medimg_kaggle.modules import get_module, run_module
        from medimg_kaggle.routing import domain_for_modality

        module_domain = get_module(MODULE_ID)["modality"]
    else:
        adapter = get_adapter(MODEL_ID)

    if MODULE_ID == "common_report_qa":
        inputs = sorted(p for p in dataset_dir.rglob("*.txt") if not p.name.endswith(".order.txt"))
    elif MODULE_ID in STUDY_DIR_MODULES:
        inputs = sorted({p.parent for p in dataset_dir.rglob("*") if p.is_file() and p.name.lower().endswith((*NIFTI_SUFFIXES, ".mha"))})
    else:
        inputs = find_inputs(dataset_dir)
    print(f"found {len(inputs)} input(s) under {dataset_dir}")

    manifest = {"model_id": MODEL_ID, "module_id": MODULE_ID or None, "dataset": DATASET_SLUG, "runs": []}
    for input_path in inputs:
        rel = input_path.relative_to(dataset_dir)
        case_id = "__".join(rel.parts).removesuffix(".gz").removesuffix(".nii") or "root"
        case_output_dir = KAGGLE_OUTPUT_ROOT / case_id
        entry = {"input": str(input_path), "output_dir": str(case_output_dir)}
        try:
            if MODULE_ID:
                dom = domain_for_modality(input_modality(input_path))
                if module_domain != "common" and dom is not None and dom != module_domain:
                    entry["status"] = "skipped"
                    entry["reason"] = f"modality domain {dom} != module domain {module_domain}"
                    manifest["runs"].append(entry)
                    continue
                # Optional order sidecar: <input>.order.json (modality, body_part, laterality, ...)
                sidecar = input_path.parent / (input_path.name.split(".")[0] + ".order.json")
                order = json.loads(sidecar.read_text()) if sidecar.exists() else None
                entry["order_provided"] = order is not None
                entry["metadata"] = run_module(MODULE_ID, input_path, output_dir=case_output_dir, order=order)
                entry["status"] = "ok"
            else:
                result = adapter.run(input_path, case_output_dir)
                entry["status"] = "ok"
                entry["output_path"] = str(result.output_path)
                entry["metadata"] = result.metadata
        except Exception as exc:  # noqa: BLE001 - record and continue to next case
            entry["status"] = "error"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["traceback"] = traceback.format_exc()
            print(f"error processing {input_path}: {exc}", file=sys.stderr)
        manifest["runs"].append(entry)

    manifest_path = KAGGLE_OUTPUT_ROOT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {manifest_path}")
    ok = sum(r["status"] == "ok" for r in manifest["runs"])
    considered = sum(r["status"] != "skipped" for r in manifest["runs"])
    if not inputs or ok == 0:
        return 2  # nothing processed: make the kernel fail visibly
    return 0 if ok == considered else 3  # 3 = partial success


if __name__ == "__main__":
    raise SystemExit(main())
