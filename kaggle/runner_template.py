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
# ---------------------------------------------------

# Upstream inference deps installed at kernel start (needs enable_internet).
PIP_REQUIREMENTS = {"totalsegmentator": ["TotalSegmentator"]}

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


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    reqs = PIP_REQUIREMENTS.get(MODEL_ID, [])
    if reqs and os.environ.get("MEDIMG_SKIP_PIP") != "1":
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *reqs])
    from medimg_kaggle.adapters import get_adapter

    dataset_dir = KAGGLE_INPUT_ROOT / DATASET_SLUG
    if not dataset_dir.exists():
        print(f"dataset directory not found: {dataset_dir}", file=sys.stderr)
        return 1

    KAGGLE_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    adapter = get_adapter(MODEL_ID)

    inputs = find_inputs(dataset_dir)
    print(f"found {len(inputs)} input(s) under {dataset_dir}")

    manifest = {"model_id": MODEL_ID, "dataset": DATASET_SLUG, "runs": []}
    for input_path in inputs:
        rel = input_path.relative_to(dataset_dir)
        case_id = "__".join(rel.parts).removesuffix(".gz").removesuffix(".nii") or "root"
        case_output_dir = KAGGLE_OUTPUT_ROOT / case_id
        entry = {"input": str(input_path), "output_dir": str(case_output_dir)}
        try:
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
    if not inputs or ok == 0:
        return 2  # nothing processed: make the kernel fail visibly
    return 0 if ok == len(inputs) else 3  # 3 = partial success


if __name__ == "__main__":
    raise SystemExit(main())
