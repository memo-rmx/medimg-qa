"""tc_organ_volumes: TotalSegmentator whole-body segmentation + per-label volumes."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from ..adapters.totalsegmentator import TotalSegmentatorAdapter


def _upstream_label_names(task: str) -> dict[int, str]:
    """Label id -> organ name from the installed TotalSegmentator, or {} if unavailable."""
    try:
        from totalsegmentator.map_to_binary import class_map
    except Exception:  # noqa: BLE001 - package absent/mocked: fall back to label_<n>
        return {}
    names = class_map.get(task) or {}
    return {int(k): str(v) for k, v in names.items()}


def run(study_path: Path | str, output_dir: Path | str | None = None, **opts: Any) -> dict[str, Any]:
    """Run TotalSegmentator (multilabel) and compute cm3 volumes per label.

    ``opts`` are forwarded to the adapter (``fast``, ``device``); an optional
    ``label_names`` dict maps integer label -> name for nicer output keys.
    """
    study_path = Path(study_path)
    output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="tc_organ_volumes_"))

    label_names = opts.pop("label_names", None) or {}
    adapter_opts = {"fast": opts.pop("fast", True), "device": opts.pop("device", "gpu"), **opts}
    result = TotalSegmentatorAdapter().run(study_path, output_dir, ml=True, **adapter_opts)

    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:  # pragma: no cover - exercised when nibabel/numpy absent
        raise RuntimeError(
            "nibabel and numpy are required to compute organ volumes. Install with `pip install nibabel numpy`."
        ) from exc

    seg_path = Path(result.output_path)
    if not seg_path.exists():
        raise RuntimeError(f"expected segmentation output at {seg_path}, but it was not created")

    img = nib.load(str(seg_path))
    data = img.get_fdata()
    voxel_volume_mm3 = float(np.prod(img.header.get_zooms()[:3]))

    if not label_names:
        label_names = _upstream_label_names(result.metadata.get("task", "total"))

    labels, counts = np.unique(data.astype(int), return_counts=True)
    volumes_cm3: dict[str, float] = {}
    for label, count in zip(labels.tolist(), counts.tolist()):
        if label == 0:
            continue
        name = label_names.get(label, f"label_{label}")
        volumes_cm3[name] = round(count * voxel_volume_mm3 / 1000.0, 2)

    return {
        "segmentation_path": str(seg_path),
        "voxel_volume_mm3": voxel_volume_mm3,
        "volumes_cm3": volumes_cm3,
        "metadata": result.metadata,
    }
