"""Shared CT helpers for the tc_* QA modules.

- ``prepare_ct``: makes sure the study is a NIfTI file (converts a DICOM series
  with dicom2nifti, a TotalSegmentator dependency) so the HU volume and the
  TotalSegmentator masks share exactly the same voxel grid.
- ``load_ct`` / ``load_mask``: load volumes reoriented to closest-canonical RAS
  (axis 2 = inferior->superior, i.e. axial slices along the last axis).
- ``segment``: runs one TotalSegmentator task (per-structure files, ml=False)
  and returns ``{structure_name: mask_path}``.

Heavy dependencies (numpy, nibabel, scipy, TotalSegmentator) are imported
lazily so the package stays importable without them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

NIFTI_SUFFIXES = (".nii.gz", ".nii")

#: TotalSegmentator tasks distributed under Apache-2.0 ("openly available for
#: any usage" in the upstream README). Anything else needs a license key and
#: must be opted into explicitly (see ``segment(..., allow_licensed=True)``).
OPEN_TASKS = frozenset(
    {"total", "lung_vessels", "lung_nodules", "cerebral_bleed", "trunk_cavities", "vertebrae_body"}
)

LUNG_LOBES = (
    "lung_upper_lobe_left",
    "lung_lower_lobe_left",
    "lung_upper_lobe_right",
    "lung_middle_lobe_right",
    "lung_lower_lobe_right",
)


def _np():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("numpy is required for the tc modules: `pip install numpy`") from exc
    return np


def _nib():
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("nibabel is required for the tc modules: `pip install nibabel`") from exc
    return nib


def ndimage():
    try:
        from scipy import ndimage as ndi
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("scipy is required for the tc modules: `pip install scipy`") from exc
    return ndi


@dataclass
class Volume:
    """A canonical (RAS) volume: ``data[x, y, z]``, ``spacing`` in mm, ``affine`` voxel->world mm."""

    data: Any
    spacing: tuple[float, float, float]
    affine: Any

    @property
    def voxel_volume_mm3(self) -> float:
        sx, sy, sz = self.spacing
        return float(sx * sy * sz)

    def world(self, ijk) -> list[float]:
        """World (RAS mm) coordinates of a voxel index (float allowed)."""
        np = _np()
        v = np.asarray(list(ijk) + [1.0], dtype=float)
        return [round(float(c), 2) for c in (self.affine @ v)[:3]]


def prepare_ct(study_path: Path | str, work_dir: Path | str) -> Path:
    """Return a NIfTI path for ``study_path`` (converting a DICOM directory if needed)."""
    study_path = Path(study_path)
    if not study_path.exists():
        raise FileNotFoundError(f"input not found: {study_path}")
    if study_path.is_file() and study_path.name.endswith(NIFTI_SUFFIXES):
        return study_path
    if study_path.is_dir():
        try:
            import dicom2nifti
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Converting a DICOM series requires dicom2nifti (installed with TotalSegmentator): "
                "`pip install dicom2nifti`, or provide a NIfTI file."
            ) from exc
        out = Path(work_dir) / "ct.nii.gz"
        out.parent.mkdir(parents=True, exist_ok=True)
        dicom2nifti.dicom_series_to_nifti(str(study_path), str(out), reorient_nifti=False)
        return out
    raise ValueError(f"unsupported CT input (expected NIfTI file or DICOM directory): {study_path}")


def _load(path: Path | str) -> Volume:
    nib = _nib()
    img = nib.as_closest_canonical(nib.load(str(path)))
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return Volume(data=img.get_fdata(dtype="float32"), spacing=zooms, affine=img.affine)


def load_ct(path: Path | str) -> Volume:
    return _load(path)


def load_mask(path: Path | str | None, like: Volume) -> Any:
    """Boolean mask aligned with ``like``; an all-False mask if the file is missing."""
    np = _np()
    if path is None or not Path(path).exists():
        return np.zeros(like.data.shape, dtype=bool)
    m = _load(path)
    if m.data.shape != like.data.shape:
        raise RuntimeError(f"mask {path} shape {m.data.shape} != CT shape {like.data.shape}")
    return m.data > 0.5


def union(masks: Iterable[Any], like: Volume) -> Any:
    np = _np()
    out = np.zeros(like.data.shape, dtype=bool)
    for m in masks:
        out |= m
    return out


def segment(
    ct_path: Path,
    out_dir: Path,
    task: str,
    roi_subset: list[str] | None = None,
    *,
    allow_licensed: bool = False,
    license_number: str | None = None,
    fast: bool = False,
    device: str = "gpu",
    adapter: Any = None,
) -> dict[str, Path]:
    """Run TotalSegmentator ``task`` with per-structure outputs; return {name: path}."""
    if task not in OPEN_TASKS and not allow_licensed:
        raise PermissionError(
            f"TotalSegmentator task {task!r} is not Apache-2.0 'open'; it needs a (free non-commercial "
            "or commercial) license from the University of Basel. Pass allow_licensed=True and "
            "license_number=... only after verifying the license terms."
        )
    if adapter is None:
        from ...adapters.totalsegmentator import TotalSegmentatorAdapter

        adapter = TotalSegmentatorAdapter()
    out_dir = Path(out_dir)
    adapter.run(
        ct_path,
        out_dir,
        task=task,
        ml=False,
        fast=bool(fast) and task == "total",  # upstream only offers fast models for some tasks
        device=device,
        roi_subset=roi_subset if task == "total" else None,
        license_number=license_number,
        quiet=True,
    )
    return {p.name[: -len(".nii.gz")]: p for p in sorted(out_dir.glob("*.nii.gz"))}


def components(mask: Any, vol: Volume, min_volume_mm3: float = 0.0) -> list[dict[str, Any]]:
    """26-connected components of ``mask`` with volume and centroid (voxel + world)."""
    np = _np()
    ndi = ndimage()
    labels, n = ndi.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    out = []
    for idx in range(1, n + 1):
        comp = labels == idx
        nvox = int(comp.sum())
        vol_mm3 = nvox * vol.voxel_volume_mm3
        if vol_mm3 < min_volume_mm3:
            continue
        com = ndi.center_of_mass(comp)
        out.append({"mask": comp, "volume_mm3": vol_mm3, "centroid_ijk": com, "centroid_mm": vol.world(com)})
    return out
