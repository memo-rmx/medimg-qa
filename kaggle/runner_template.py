"""Template Kaggle kernel script.

`medimg-kaggle generate-job` copies this file into a job directory and fills
in MODEL_ID / DATASET_SLUG below. It can also be run standalone (e.g. for a
local smoke test) by overriding those two constants via environment
variables, so it stays a normal, importable/testable Python module.

On Kaggle, it reads every NIfTI file and DICOM directory under
/kaggle/input/<DATASET_SLUG>, runs the configured model adapter on each, and
writes outputs plus a manifest.json under /kaggle/working/outputs.

Common contract (docs/contrato_comun.md): the manifest never carries original
file/folder names or paths. Each case is identified by
``contract.case_pseudo_id(<path relative to the dataset>)`` (``file-<hmac>``),
which is also the name of its output folder (``output_dir`` is relative to the
outputs root). Module/adapter results go through the allowlist in
``medimg_kaggle.qa.export`` (unauthorized fields dropped or ``<redacted>``,
counted in ``redacted_fields``; output paths relative to the case folder), and
errors are exported only as exception type + scrubbed message (no traceback).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# --- filled in by `medimg-kaggle generate-job` ---
MODEL_ID = os.environ.get("MEDIMG_MODEL_ID", "totalsegmentator")
DATASET_SLUG = os.environ.get("MEDIMG_DATASET", "REPLACE_WITH_DATASET_SLUG")
# If set, run a QA module (models/modules.yaml) instead of a raw model adapter,
# routing inputs by DICOM Modality and skipping mismatches.
MODULE_ID = os.environ.get("MEDIMG_MODULE_ID", "")
# License opt-ins (common contract). Empty = refuse non_commercial / gated /
# default_enabled:false models. Set via generate-job --allow-* / --enable-model.
ALLOW_NON_COMMERCIAL = os.environ.get("MEDIMG_ALLOW_NON_COMMERCIAL", "")
ALLOW_GATED = os.environ.get("MEDIMG_ALLOW_GATED", "")
ENABLE_MODELS = os.environ.get("MEDIMG_ENABLE_MODELS", "")
# ---------------------------------------------------

# Upstream inference deps installed at kernel start (needs enable_internet).
PIP_REQUIREMENTS = {
    "totalsegmentator": ["TotalSegmentator"],
    "tc_organ_volumes": ["TotalSegmentator"],
    "rx_chest": ["torchxrayvision"],
    "common_technical_qa": ["pydicom"],
    # ECO: torch/torchvision come preinstalled on Kaggle GPU images. The two
    # learned models need MEDIMG_ALLOW_RESTRICTED_WEIGHTS=1 plus local weights
    # (MEDIMG_ECHONET_WEIGHTS; MEDIMG_TRFE_REPO + MEDIMG_TRFE_WEIGHTS).
    "eco_technical_qa": ["pydicom"],
    "eco_thyroid_tirads": ["pydicom"],
    "eco_echo_ef": ["pydicom"],
}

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


def _truthy(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def license_gate() -> str | None:
    """Apply the license gate to the configured module/model. Returns the refusal text, or None."""
    from medimg_kaggle.qa.license_audit import LicenseError, ensure_model_allowed, ensure_module_allowed

    opts = {
        "allow_non_commercial": _truthy(ALLOW_NON_COMMERCIAL),
        "allow_gated": _truthy(ALLOW_GATED),
        "enable_models": [m.strip() for m in ENABLE_MODELS.split(",") if m.strip()],
    }
    try:
        if MODULE_ID:
            from medimg_kaggle.modules import get_module, license_gate_mode

            module = get_module(MODULE_ID)
            if license_gate_mode(module) == "on_use":
                # Whether a catalog model runs depends on each case (e.g.
                # manual/sidecar inputs need none), so the module applies the
                # same gate per case at the point of use; a refused case is
                # recorded as status "blocked_by_license".
                return None
            ensure_module_allowed(module, **opts)
        else:
            ensure_model_allowed(MODEL_ID, **opts)
    except LicenseError as exc:
        return str(exc)
    return None


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    # License gate first: a blocked model must not even get its deps installed.
    refusal = license_gate()
    if refusal:
        KAGGLE_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        manifest = {"model_id": MODEL_ID, "module_id": MODULE_ID or None, "dataset": DATASET_SLUG,
                    "status": "blocked_by_license", "reason": refusal, "runs": []}
        (KAGGLE_OUTPUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"license gate refused this job: {refusal}", file=sys.stderr)
        return 4  # 4 = blocked by the license gate
    reqs = PIP_REQUIREMENTS.get(MODULE_ID or MODEL_ID, [])
    if reqs and os.environ.get("MEDIMG_SKIP_PIP") != "1":
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *reqs])
    from medimg_kaggle.adapters import get_adapter
    from medimg_kaggle.qa import contract, export
    from medimg_kaggle.qa.license_audit import LicenseError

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
    elif MODULE_ID == "common_prior_comparison":
        # Current-study JSON files; the prior comes from a <stem>.prior.json sidecar.
        inputs = sorted(p for p in dataset_dir.rglob("*.json")
                        if not p.name.endswith((".prior.json", ".order.json")))
    else:
        inputs = find_inputs(dataset_dir)
    print(f"found {len(inputs)} input(s) under {dataset_dir}")

    manifest = {"model_id": MODEL_ID, "module_id": MODULE_ID or None, "dataset": DATASET_SLUG, "runs": []}
    for input_path in inputs:
        rel = input_path.relative_to(dataset_dir)
        # Pseudonymized case id: neither the manifest nor the output folder
        # names carry the original file/folder names.
        case_id = contract.case_pseudo_id(rel)
        case_output_dir = KAGGLE_OUTPUT_ROOT / case_id
        hide = contract.input_replacements(input_path, dataset_dir)  # for free text (errors)
        hide_paths = contract.input_replacements(input_path, dataset_dir, stems=False)  # for results
        # output_dir is relative to the outputs root (== case_id): no file-system paths in the manifest.
        entry = {"input": case_id, "output_dir": case_id}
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
                result = run_module(
                    MODULE_ID, input_path, output_dir=case_output_dir, order=order,
                    allow_non_commercial=_truthy(ALLOW_NON_COMMERCIAL), allow_gated=_truthy(ALLOW_GATED),
                    enable_models=[m.strip() for m in ENABLE_MODELS.split(",") if m.strip()],
                )
                # Allowlist: only fields declared in export.MODULE_SCHEMAS survive.
                entry["metadata"], redacted = export.export_structured(
                    result, export.schema_for(module_id=MODULE_ID),
                    output_dir=case_output_dir, replacements=hide_paths)
                entry["redacted_fields"] = redacted
                if isinstance(result, dict) and result.get("pixel_export_blocked"):
                    entry["pixel_export_blocked"] = True  # burned-in PHI: do not publish pixel outputs
                entry["status"] = "ok"
            else:
                result = adapter.run(input_path, case_output_dir)
                entry["status"] = "ok"
                entry["output_path"], redacted_path = export.export_output_path(
                    result.output_path, case_output_dir, hide_paths)
                entry["metadata"], redacted = export.export_structured(
                    result.metadata, export.schema_for(model_id=MODEL_ID),
                    output_dir=case_output_dir, replacements=hide_paths)
                entry["redacted_fields"] = redacted + redacted_path
        except Exception as exc:  # noqa: BLE001 - record and continue to next case
            # Only the exception type + a scrubbed message leave the kernel:
            # no traceback, no input paths/names, no file-system paths, no UIDs.
            entry.pop("metadata", None)
            entry.pop("output_path", None)
            entry.pop("redacted_fields", None)
            entry.update(contract.error_fields(exc, hide))
            if isinstance(exc, LicenseError):  # license_gate: on_use modules refuse per case
                entry["status"] = "blocked_by_license"
            print(f"error processing {case_id}: {entry['error']}", file=sys.stderr)
        manifest["runs"].append(entry)

    manifest_path = KAGGLE_OUTPUT_ROOT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {manifest_path}")
    ok = sum(r["status"] == "ok" for r in manifest["runs"])
    considered = sum(r["status"] != "skipped" for r in manifest["runs"])
    if considered and all(r["status"] == "blocked_by_license" for r in manifest["runs"] if r["status"] != "skipped"):
        return 4  # every case refused by the (on_use) license gate
    if not inputs or ok == 0:
        return 2  # nothing processed: make the kernel fail visibly
    return 0 if ok == considered else 3  # 3 = partial success


if __name__ == "__main__":
    raise SystemExit(main())
