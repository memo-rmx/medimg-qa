"""Generate, push and check the status of Kaggle kernel jobs for cataloged models."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .catalog import get_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNNER_TEMPLATE = PROJECT_ROOT / "kaggle" / "runner_template.py"
KERNEL_METADATA_TEMPLATE = PROJECT_ROOT / "kaggle" / "kernel-metadata.json"
PACKAGE_SRC = PROJECT_ROOT / "src" / "medimg_kaggle"
CATALOG_DIR = PROJECT_ROOT / "models" / "catalog"
MODULES_YAML = PROJECT_ROOT / "models" / "modules.yaml"


class JobError(Exception):
    """Raised for invalid job directories or failed Kaggle CLI calls."""


def generate_job(
    model_id: str,
    dataset: str,
    out_dir: Path | str,
    *,
    title: str | None = None,
    module_id: str | None = None,
    allow_non_commercial: bool = False,
    allow_gated: bool = False,
    enable_models: list[str] | None = None,
) -> Path:
    """Create a self-contained Kaggle job directory for ``model_id`` over ``dataset``.

    ``dataset`` is a Kaggle dataset slug, e.g. ``"someuser/some-ct-dataset"``.
    The job directory bundles: runner.py (customized from the template),
    kernel-metadata.json, a copy of this package, and the catalog YAML, so it
    can be pushed to Kaggle standalone.

    License opt-ins (``allow_non_commercial``, ``allow_gated``,
    ``enable_models``) are baked into runner.py; without them the runner's
    license gate refuses non_commercial / gated / default_enabled:false models.
    """
    entry = get_model(model_id)  # raises CatalogError if unknown
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runner_text = RUNNER_TEMPLATE.read_text()
    runner_text = runner_text.replace(
        'MODEL_ID = os.environ.get("MEDIMG_MODEL_ID", "totalsegmentator")',
        f'MODEL_ID = os.environ.get("MEDIMG_MODEL_ID", {model_id!r})',
    ).replace(
        'DATASET_SLUG = os.environ.get("MEDIMG_DATASET", "REPLACE_WITH_DATASET_SLUG")',
        f'DATASET_SLUG = os.environ.get("MEDIMG_DATASET", {dataset.split("/")[-1]!r})',
    ).replace(
        'MODULE_ID = os.environ.get("MEDIMG_MODULE_ID", "")',
        f'MODULE_ID = os.environ.get("MEDIMG_MODULE_ID", {(module_id or "")!r})',
    ).replace(
        'ALLOW_NON_COMMERCIAL = os.environ.get("MEDIMG_ALLOW_NON_COMMERCIAL", "")',
        f'ALLOW_NON_COMMERCIAL = os.environ.get("MEDIMG_ALLOW_NON_COMMERCIAL", {("1" if allow_non_commercial else "")!r})',
    ).replace(
        'ALLOW_GATED = os.environ.get("MEDIMG_ALLOW_GATED", "")',
        f'ALLOW_GATED = os.environ.get("MEDIMG_ALLOW_GATED", {("1" if allow_gated else "")!r})',
    ).replace(
        'ENABLE_MODELS = os.environ.get("MEDIMG_ENABLE_MODELS", "")',
        f'ENABLE_MODELS = os.environ.get("MEDIMG_ENABLE_MODELS", {",".join(enable_models or [])!r})',
    )
    (out_dir / "runner.py").write_text(runner_text)

    dest_pkg = out_dir / "medimg_kaggle"
    if dest_pkg.exists():
        shutil.rmtree(dest_pkg)
    shutil.copytree(PACKAGE_SRC, dest_pkg)
    if (out_dir / "catalog").exists():
        shutil.rmtree(out_dir / "catalog")
    shutil.copytree(CATALOG_DIR, out_dir / "catalog")
    shutil.copy2(MODULES_YAML, out_dir / "modules.yaml")

    slug = out_dir.name
    metadata = json.loads(KERNEL_METADATA_TEMPLATE.read_text())
    metadata.update(
        {
            "title": title or f"medimg-kaggle {model_id} on {dataset}",
            "code_file": "runner.py",
            "dataset_sources": [dataset],
        }
    )
    metadata["id"] = metadata["id"].replace("REPLACE_WITH_KAGGLE_USERNAME/REPLACE_WITH_SLUG", f"REPLACE_WITH_KAGGLE_USERNAME/{slug}")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))

    (out_dir / "job.json").write_text(
        json.dumps({"model_id": model_id, "module_id": module_id, "dataset": dataset, "catalog_entry": entry}, indent=2)
    )
    return out_dir


def push_job(job_dir: Path | str, *, dry_run: bool = True) -> dict[str, Any]:
    """Push a generated job directory with `kaggle kernels push -p <job_dir>`.

    Never touches the network when ``dry_run`` is True (the default): it only
    validates the directory and returns the command that would run.
    """
    job_dir = Path(job_dir)
    metadata_path = job_dir / "kernel-metadata.json"
    if not metadata_path.exists():
        raise JobError(f"{job_dir} has no kernel-metadata.json; run generate-job first")

    cmd = ["kaggle", "kernels", "push", "-p", str(job_dir)]
    if dry_run:
        return {"dry_run": True, "command": cmd, "would_push": str(job_dir)}

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise JobError(f"kaggle kernels push failed: {proc.stderr.strip()}")
    return {"dry_run": False, "command": cmd, "stdout": proc.stdout, "stderr": proc.stderr}


def job_status(slug: str, *, dry_run: bool = False) -> dict[str, Any]:
    """Check a pushed kernel's status with `kaggle kernels status <slug>`."""
    cmd = ["kaggle", "kernels", "status", slug]
    if dry_run:
        return {"dry_run": True, "command": cmd}

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise JobError(f"kaggle kernels status failed: {proc.stderr.strip()}")
    return {"dry_run": False, "command": cmd, "stdout": proc.stdout.strip(), "stderr": proc.stderr}
