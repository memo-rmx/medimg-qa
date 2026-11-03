"""Shared CT helpers for the tc_* QA modules.

- ``prepare_ct``: makes sure the study is a NIfTI file (converts a DICOM series
  with dicom2nifti, a TotalSegmentator dependency) so the HU volume and the
  TotalSegmentator masks share exactly the same voxel grid.
- ``load_ct`` / ``load_mask``: load volumes reoriented to closest-canonical RAS
  (axis 2 = inferior->superior, i.e. axial slices along the last axis).
- ``segment``: runs one TotalSegmentator task (per-structure files, ml=False)
  and returns ``{structure_name: mask_path}``.

Identity and pseudonymization come from the common contract
(``medimg_kaggle.qa.contract``, docs/contrato_comun.md).

Exception messages and ``reason`` fields never include file paths or file
names (they may encode patient identifiers).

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


class MaskError(RuntimeError):
    """Base class for segmentation-mask problems (never silently replaced by zeros)."""


class MissingMaskError(MaskError):
    """The expected TotalSegmentator output file does not exist.

    Distinct from a *valid empty* segmentation: upstream (ml=False) writes one
    file per requested structure even when nothing was found, so a missing
    file means the run failed or the wrong task/ROI was used.
    """


class MaskGeometryError(MaskError):
    """Mask and CT do not share the same voxel grid (shape/affine/orientation/spacing)."""


#: Max allowed affine difference (mm) between CT and mask grids.
AFFINE_ATOL_MM = 1e-3


@dataclass
class Volume:
    """A canonical (RAS) volume: ``data[x, y, z]``, ``spacing`` in mm, ``affine`` voxel->world mm.

    ``source`` keeps the original (non-canonical) nibabel image so masks can
    be checked against, or explicitly resampled onto, the native CT grid.
    """

    data: Any
    spacing: tuple[float, float, float]
    affine: Any
    source: Any = None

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
        raise FileNotFoundError("CT input not found")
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
    raise ValueError("unsupported CT input (expected NIfTI file or DICOM directory)")


def _canonical(img) -> Volume:
    nib = _nib()
    can = nib.as_closest_canonical(img)
    zooms = tuple(float(z) for z in can.header.get_zooms()[:3])
    return Volume(data=can.get_fdata(dtype="float32"), spacing=zooms, affine=can.affine, source=img)


def load_ct(path: Path | str) -> Volume:
    return _canonical(_nib().load(str(path)))


def geometry_mismatches(img, ref) -> list[str]:
    """Differences between two images' native grids (empty list = same grid)."""
    np = _np()
    nib = _nib()
    issues = []
    if tuple(img.shape[:3]) != tuple(ref.shape[:3]):
        issues.append(f"shape {tuple(img.shape[:3])} != {tuple(ref.shape[:3])}")
    a, b = nib.aff2axcodes(img.affine), nib.aff2axcodes(ref.affine)
    if a != b:
        issues.append(f"orientation {''.join(a)} != {''.join(b)}")
    za = np.asarray(img.header.get_zooms()[:3], dtype=float)
    zb = np.asarray(ref.header.get_zooms()[:3], dtype=float)
    if not np.allclose(za, zb, atol=AFFINE_ATOL_MM):
        issues.append(f"spacing {za.round(4).tolist()} != {zb.round(4).tolist()}")
    if not np.allclose(img.affine, ref.affine, atol=AFFINE_ATOL_MM):
        issues.append("affine differs (origin/direction)")
    return issues


def load_mask(path: Path | str | None, like: Volume, *, resample: bool = False) -> Any:
    """Boolean mask on the canonical grid of ``like``.

    Raises ``MissingMaskError`` if the file does not exist and
    ``MaskGeometryError`` if its native grid (shape, orientation, spacing,
    affine) differs from the CT's. With ``resample=True`` a mismatching mask is
    instead resampled explicitly onto the CT grid (nearest neighbour).
    An existing all-zero file is a valid *empty* segmentation.
    """
    if path is None or not Path(path).exists():
        raise MissingMaskError("segmentation output missing")
    nib = _nib()
    img = nib.load(str(path))
    ref = like.source
    if ref is None:
        raise MaskGeometryError("reference CT volume has no source image; load it with load_ct()")
    issues = geometry_mismatches(img, ref)
    if issues:
        if not resample:
            raise MaskGeometryError(f"mask is not on the CT grid: {'; '.join(issues)}")
        from nibabel.processing import resample_from_to

        img = resample_from_to(img, ref, order=0)
    return _canonical(img).data > 0.5


def require_mask(masks: dict[str, Path], name: str, like: Volume, *, resample: bool = False) -> Any:
    """``load_mask`` for a structure expected in a ``segment()`` result.

    Error messages name the structure, never the file path.
    """
    path = masks.get(name)
    if path is None or not Path(path).exists():
        raise MissingMaskError(f"segmentation output missing for structure {name!r}")
    try:
        return load_mask(path, like, resample=resample)
    except MaskGeometryError as exc:
        raise MaskGeometryError(f"structure {name!r}: {exc}") from None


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
    if task not in OPEN_TASKS:
        if not allow_licensed:
            raise PermissionError(
                f"TotalSegmentator task {task!r} is not Apache-2.0 'open'; it needs a (free non-commercial "
                "or commercial) license from the University of Basel. Pass allow_licensed=True and "
                "license_number=... only after verifying the license terms."
            )
        if not license_number or not str(license_number).strip():
            raise PermissionError(
                f"allow_licensed=True for task {task!r} requires an explicit license_number "
                "(TotalSegmentator license key, e.g. 'aca_...'); none was given."
            )
    elif license_number:
        license_number = None  # never forward a license key to open tasks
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

