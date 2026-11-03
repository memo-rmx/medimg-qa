"""Shared helpers for the RM (MRI) adapters.

Multi-sequence MRI studies (BraTS, PI-CAI, LST-AI) are passed as a *study
directory* holding one image per sequence **directly inside it** (no
recursion: sub-folders are other studies/cases and are never mixed in).
``find_sequences`` picks each sequence by filename keyword.

Safety checks shared by the adapters:

* ``check_same_study``: every sequence must come from the same DICOM study
  (``StudyInstanceUID`` read from dcm2niix/BIDS JSON sidecars when present).
  The UID itself is never copied into results. Differing UIDs are rejected;
  missing UIDs are reported as ``unverified``/``partial`` (warning, not
  blocking) unless ``require_study_uid=True``. Single-volume inputs skip it.
* ``check_prior_identity``: a prior study (follow-up comparisons) must carry
  a pseudonymised ``identity`` block of the same patient and another study
  (strict: mandatory for any longitudinal comparison).
* ``check_spatial_match``: same grid (shape, spacing, orientation, affine)
  for models that need voxel-aligned channels.
* ``prepare_image``: per-backend file formats; anything else is converted to
  NIfTI with SimpleITK (or nibabel) into a temporary working directory, or
  rejected with a clear error.

Everything heavy (numpy, nibabel, scipy, SimpleITK) is imported lazily.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

IMAGE_SUFFIXES = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd", ".mgz")
NIBABEL_SUFFIXES = (".nii.gz", ".nii", ".mgz")
SITK_SUFFIXES = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd")


class MissingSequenceError(FileNotFoundError):
    """A required MRI sequence could not be found in the study directory."""


class StudyMismatchError(ValueError):
    """Sequences belong to different studies (StudyInstanceUID differs or is unverifiable)."""


class SpatialMismatchError(ValueError):
    """Sequences are not on the same voxel grid / physical space."""


class UnsupportedFormatError(ValueError):
    """Image format not supported by the backend and no converter available."""


def image_suffix(path: Path | str) -> str:
    name = Path(path).name.lower()
    for suffix in IMAGE_SUFFIXES:
        if name.endswith(suffix):
            return suffix
    return Path(path).suffix.lower()


def _is_image(path: Path) -> bool:
    return path.is_file() and path.name.lower().endswith(IMAGE_SUFFIXES)


def _stem(path: Path) -> str:
    name = path.name.lower()
    suffix = image_suffix(path)
    return name[: -len(suffix)] if name.endswith(suffix) else name


def _tokens(stem: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", stem) if t]


def _direct_images(study_path: Path) -> list[Path]:
    """Images directly inside ``study_path`` (never recursive)."""
    return sorted(p for p in study_path.iterdir() if _is_image(p))


def _nested_hint(study_path: Path) -> str:
    nested = [p for p in study_path.iterdir() if p.is_dir() and any(_is_image(q) for q in p.rglob("*"))]
    if not nested:
        return ""
    return (
        f" Sub-folders with images ({', '.join(sorted(p.name for p in nested))}) are treated as "
        "separate studies and are not searched."
    )


def find_sequences(
    study_path: Path | str,
    patterns: Mapping[str, Sequence[str]],
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Map sequence name -> image path directly inside ``study_path``.

    ``patterns`` maps each required sequence to filename tokens tried in
    order, e.g. ``{"t1c": ["t1c", "t1ce", "t1gd"], "t1": ["t1", "t1w"]}``.
    A token matches a whole ``_``/``-``/``.``-separated part of the filename
    stem (so ``t1`` does not match ``t1c``), or the full stem. Explicit
    ``overrides`` (sequence -> path) win over discovery. Each file is used
    for at most one sequence. Sub-directories are NOT searched.
    """
    study_path = Path(study_path)
    overrides = dict(overrides or {})
    found: dict[str, Path] = {}
    for name, path in overrides.items():
        if path:
            found[name] = Path(path)

    if not study_path.is_dir():
        raise MissingSequenceError(
            f"expected a study directory with one image per sequence ({', '.join(patterns)}), "
            f"got a file or missing path: {study_path.name}"
        )
    candidates = _direct_images(study_path)
    used = {p.resolve() for p in found.values()}
    for name, tokens in patterns.items():
        if name in found:
            continue
        for token in tokens:
            match = next(
                (
                    p
                    for p in candidates
                    if p.resolve() not in used and (token in _tokens(_stem(p)) or _stem(p) == token)
                ),
                None,
            )
            if match is not None:
                found[name] = match
                used.add(match.resolve())
                break

    missing = [name for name in patterns if name not in found]
    if missing:
        names = ", ".join(p.name for p in candidates) or "none"
        raise MissingSequenceError(
            f"missing sequence(s) {missing} in study folder {study_path.name!r} (image files: {names}). "
            f"Name files with one of the tokens {dict((m, list(patterns[m])) for m in missing)} "
            f"or pass explicit paths.{_nested_hint(study_path)}"
        )
    return {name: found[name] for name in patterns}


def single_image(study_path: Path | str, preferred: Iterable[str] = ()) -> Path:
    """Return an image: the path itself, or the best match directly inside a directory."""
    study_path = Path(study_path)
    if study_path.is_file():
        return study_path
    if not study_path.is_dir():
        raise FileNotFoundError(f"input not found: {study_path.name}")
    candidates = _direct_images(study_path)
    for token in preferred:
        for p in candidates:
            if token in _tokens(_stem(p)):
                return p
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f"no image directly inside {study_path.name!r}; convert DICOM first (e.g. `dcm2niix`)."
            + _nested_hint(study_path)
        )
    raise FileNotFoundError(
        f"ambiguous input: {len(candidates)} images in {study_path.name!r} and none matches {list(preferred)}"
    )


# --- study identity -----------------------------------------------------------


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name[: -len(image_suffix(path))] + ".json")


def study_uid(path: Path) -> str | None:
    """StudyInstanceUID from the image's JSON sidecar (dcm2niix/BIDS), if any."""
    sidecar = _sidecar(Path(path))
    if not sidecar.exists():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    uid = data.get("StudyInstanceUID") if isinstance(data, dict) else None
    if not uid:
        return None
    return str(uid).strip() or None


def check_same_study(seqs: Mapping[str, Path], require: bool = False) -> dict[str, Any]:
    """Multi-sequence check: all sequences must share one StudyInstanceUID *when known*.

    Only for studies made of several volumes that must come from one study
    (BraTS, PI-CAI, LST-AI). Single-volume inputs (SynthSeg) do not call it.

    * UIDs that differ -> StudyMismatchError (always).
    * all sequences carry the same UID -> ``status="consistent"``.
    * some carry a UID, others none -> ``status="partial"`` + ``warning``.
    * none carries a UID (anonymised NIfTI without sidecar) ->
      ``status="unverified"`` + ``warning``; not blocking.

    ``require=True`` (adapter option ``require_study_uid=True``, opt-in) turns
    any missing UID into a StudyMismatchError. The UID itself is never
    returned. Strict identity is enforced for longitudinal comparisons
    (``check_prior_identity``), not here.
    """
    uids = {name: study_uid(p) for name, p in seqs.items()}
    known = {u for u in uids.values() if u}
    if len(known) > 1:
        groups: dict[str, list[str]] = {}
        for name, u in uids.items():
            if u:
                groups.setdefault(u, []).append(name)
        raise StudyMismatchError(
            "sequences come from different studies (StudyInstanceUID differs): "
            + " vs ".join("+".join(sorted(g)) for g in groups.values())
        )
    missing = sorted(name for name, u in uids.items() if not u)
    if require and missing:
        raise StudyMismatchError(
            f"StudyInstanceUID required but missing for {missing}: add the dcm2niix/BIDS JSON sidecar "
            "(<image>.json with StudyInstanceUID) next to each image."
        )
    if not known:
        return {"status": "unverified", "missing": missing,
                "warning": "no StudyInstanceUID sidecar: same-study origin of the sequences not verified"}
    if missing:
        return {"status": "partial", "missing": missing,
                "warning": f"StudyInstanceUID missing for {missing}: same-study origin only partly verified"}
    return {"status": "consistent", "missing": []}


def require_study_uid(opts: Mapping[str, Any]) -> bool:
    """Adapter option ``require_study_uid`` (opt-in, default False) for multi-sequence studies."""
    return bool(opts.get("require_study_uid", False))


#: A DICOM UID in clear text (digits separated by dots, e.g. ``1.2.840.113619...``).
_DICOM_UID_RE = re.compile(r"^\s*\d+(\.\d+)+\s*$")


def looks_like_dicom_uid(value: Any) -> bool:
    return isinstance(value, str) and bool(_DICOM_UID_RE.match(value))


def check_prior_identity(current: Any, prior: Any) -> dict[str, Any]:
    """Validate that a prior study belongs to the same patient and is a different study.

    ``current`` and ``prior`` are ``identity`` blocks of the common contract
    (``{"patient_pseudo_id": ..., "study_pseudo_id": ...}``, pseudonymised).
    Returns ``{"status": "verified"}`` or ``{"status": "rejected", "reason": ...}``.
    The reason never quotes the identifiers themselves. Unlike the generic
    contract, a missing identifier is a rejection here (the prior count would
    otherwise be unattributable).
    """
    keys = ("patient_pseudo_id", "study_pseudo_id")
    for label, block in (("current", current), ("prior", prior)):
        if not isinstance(block, Mapping):
            return {"status": "rejected", "reason": f"missing identity block for the {label} study"}
        for key in keys:
            value = block.get(key)
            if not isinstance(value, str) or not value.strip():
                return {"status": "rejected", "reason": f"{label} identity lacks {key}"}
            if looks_like_dicom_uid(value):
                return {"status": "rejected",
                        "reason": f"{label} {key} looks like a clear-text DICOM UID (not pseudonymised)"}
    if current["patient_pseudo_id"].strip() != prior["patient_pseudo_id"].strip():
        return {"status": "rejected", "reason": "prior study belongs to a different patient"}
    if current["study_pseudo_id"].strip() == prior["study_pseudo_id"].strip():
        return {"status": "rejected", "reason": "prior study is the same study as the current one"}
    return {"status": "verified"}


# --- formats ------------------------------------------------------------------


def prepare_image(path: Path, allowed: Sequence[str], workdir: Path, name: str) -> Path:
    """Return ``path`` if its format is allowed, else a NIfTI conversion in ``workdir``.

    Conversion uses nibabel for .nii/.mgz and SimpleITK for .mha/.mhd/.nrrd.
    The converted file lives only in ``workdir`` (a temporary directory).
    """
    path = Path(path)
    suffix = image_suffix(path)
    if suffix in allowed:
        return path
    target = ".nii.gz" if ".nii.gz" in allowed else (allowed[0] if allowed else ".nii.gz")
    if target not in (".nii.gz", ".nii"):
        raise UnsupportedFormatError(f"{path.name}: format {suffix} not supported (allowed: {list(allowed)})")
    workdir.mkdir(parents=True, exist_ok=True)
    dst = workdir / f"{name}{target}"
    if suffix in NIBABEL_SUFFIXES:
        import nibabel as nib

        nib.save(nib.load(str(path)), str(dst))
        return dst
    if suffix in SITK_SUFFIXES:
        try:
            import SimpleITK as sitk
        except ImportError as exc:
            raise UnsupportedFormatError(
                f"{path.name}: format {suffix} is not supported by this backend (allowed: {list(allowed)}). "
                "Install SimpleITK (`pip install SimpleITK`) for automatic conversion to NIfTI, "
                "or convert it beforehand."
            ) from exc
        sitk.WriteImage(sitk.ReadImage(str(path)), str(dst))
        return dst
    raise UnsupportedFormatError(f"{path.name}: unknown image format {suffix}")


# --- geometry -----------------------------------------------------------------


def read_geometry(path: Path) -> tuple[Any, tuple[int, ...]]:
    """(4x4 RAS affine, spatial shape) from the header, without loading voxels."""
    import numpy as np

    path = Path(path)
    if image_suffix(path) in NIBABEL_SUFFIXES:
        import nibabel as nib

        img = nib.load(str(path))
        return np.asarray(img.affine, dtype=float), tuple(int(s) for s in img.shape[:3])
    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    spacing = np.asarray(reader.GetSpacing(), dtype=float)[:3]
    direction = np.asarray(reader.GetDirection(), dtype=float).reshape(reader.GetDimension(), -1)[:3, :3]
    origin = np.asarray(reader.GetOrigin(), dtype=float)[:3]
    lps_to_ras = np.diag([-1.0, -1.0, 1.0])
    affine = np.eye(4)
    affine[:3, :3] = lps_to_ras @ direction @ np.diag(spacing)
    affine[:3, 3] = lps_to_ras @ origin
    return affine, tuple(int(s) for s in reader.GetSize()[:3])


def _axcodes(affine: Any) -> str:
    import nibabel as nib

    return "".join(nib.aff2axcodes(affine))


def check_spatial_match(
    geometries: Mapping[str, tuple[Any, tuple[int, ...]]],
    atol_mm: float = 0.5,
    atol_direction: float = 1e-3,
    same_grid: bool = True,
    max_center_offset_mm: float | None = None,
) -> None:
    """Raise SpatialMismatchError unless all sequences share the same space.

    ``same_grid=True``: identical shape, spacing (``atol_mm``), orientation
    and origin (``atol_mm``) - required for voxel-wise multi-channel models.
    ``same_grid=False``: only the physical centres must lie within
    ``max_center_offset_mm`` (models that resample internally).
    """
    import numpy as np

    items = list(geometries.items())
    ref_name, (ref_aff, ref_shape) = items[0]
    ref_zooms = np.linalg.norm(ref_aff[:3, :3], axis=0)
    ref_dir = ref_aff[:3, :3] / ref_zooms

    def centre(aff: Any, shape: tuple[int, ...]) -> Any:
        return aff[:3, :3] @ ((np.asarray(shape, dtype=float) - 1) / 2.0) + aff[:3, 3]

    problems: list[str] = []
    for name, (aff, shape) in items[1:]:
        if same_grid:
            zooms = np.linalg.norm(aff[:3, :3], axis=0)
            if tuple(shape) != tuple(ref_shape):
                problems.append(f"{name}: shape {tuple(shape)} != {ref_name} {tuple(ref_shape)}")
            if not np.allclose(zooms, ref_zooms, atol=min(atol_mm, 0.01)):
                problems.append(f"{name}: spacing {np.round(zooms, 3).tolist()} != {ref_name} {np.round(ref_zooms, 3).tolist()} mm")
            if not np.allclose(aff[:3, :3] / zooms, ref_dir, atol=atol_direction):
                problems.append(f"{name}: orientation {_axcodes(aff)} != {ref_name} {_axcodes(ref_aff)}")
            shift = float(np.linalg.norm(aff[:3, 3] - ref_aff[:3, 3]))
            if shift > atol_mm:
                problems.append(f"{name}: origin shifted {shift:.1f} mm from {ref_name}")
        elif max_center_offset_mm is not None:
            offset = float(np.linalg.norm(centre(aff, shape) - centre(ref_aff, ref_shape)))
            if offset > max_center_offset_mm:
                problems.append(f"{name}: centre {offset:.1f} mm from {ref_name} (> {max_center_offset_mm} mm)")
    if problems:
        raise SpatialMismatchError(
            "sequences are not co-registered / do not share the same space: " + "; ".join(problems)
        )


# --- misc ---------------------------------------------------------------------


def run_command(cmd: Sequence[str], env: Mapping[str, str] | None = None, cwd: Path | None = None) -> str:
    """Run an upstream CLI, raising RuntimeError with its output tail on failure."""
    full_env = {**os.environ, **(env or {})}
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=full_env,
            cwd=str(cwd) if cwd else None,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"command not found: {cmd[0]!r}. Is the upstream tool installed?") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed with exit code {proc.returncode}:\n{(proc.stdout or '')[-2000:]}")
    return proc.stdout or ""


def which(executable: str) -> str | None:
    return shutil.which(executable)


def connected_components(mask: Any, connectivity: int = 26) -> tuple[Any, int]:
    """Label connected components of a 3D boolean mask (scipy.ndimage)."""
    import numpy as np

    try:
        from scipy import ndimage
    except ImportError as exc:  # pragma: no cover - scipy is in the dev/rm extras
        raise RuntimeError("scipy is required for lesion counting: `pip install scipy`.") from exc
    if connectivity not in (6, 18, 26):
        raise ValueError("connectivity must be 6, 18 or 26")
    rank = {6: 1, 18: 2, 26: 3}[connectivity]
    structure = ndimage.generate_binary_structure(3, rank)
    labels, n = ndimage.label(np.asarray(mask, dtype=bool), structure=structure)
    return labels, int(n)


def voxel_volume_mm3(zooms: Sequence[float]) -> float:
    vol = 1.0
    for z in list(zooms)[:3]:
        vol *= float(z)
    return vol


def noncommercial_opt_in(opts: Mapping[str, Any]) -> bool:
    """True when the caller explicitly accepted non-commercial model terms."""
    if opts.get("accept_noncommercial"):
        return True
    return os.environ.get("MEDIMG_ACCEPT_NONCOMMERCIAL", "") == "1"
