"""Shared helpers for the mammography (MG) QA modules.

Loads a screening/diagnostic mammography study from DICOM, identifies the four
standard views (L-CC, R-CC, L-MLO, R-MLO) from the DICOM headers, and offers
numpy-only preprocessing (resize, breast bounding box, standardization) plus
a license gate for catalog models flagged ``non_commercial``/``gated``.

Everything here works on synthetic data in tests: never feed real patient
data into this repository's tests.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The four standard screening views, in the order the NYU density model expects.
VIEWS = ("L-CC", "R-CC", "L-MLO", "R-MLO")

#: license_flags that require an explicit opt-in before running a model.
RESTRICTED_FLAGS = {"non_commercial", "gated"}


class MgInputError(ValueError):
    """Raised when a mammography study is missing views or is malformed."""


class LicenseRestrictedError(PermissionError):
    """Raised when a model's weights are non-commercial/gated and no opt-in was given."""


@dataclass
class MgImage:
    view: str  # one of VIEWS
    pixels: Any  # 2D float32 numpy array (higher = denser tissue)
    source: str  # file path the image came from


def check_model_license(model_id: str, allow_restricted: bool = False) -> dict[str, Any]:
    """Return the catalog entry, refusing ``non_commercial``/``gated`` weights unless opted in."""
    from ..catalog import get_model

    entry = get_model(model_id)
    flags = set(entry.get("license_flags") or [])
    restricted = sorted(flags & RESTRICTED_FLAGS)
    if restricted and not allow_restricted:
        raise LicenseRestrictedError(
            f"Model {model_id!r} has license flags {restricted} "
            f"(weights: {entry.get('license_weights', 'unknown')}). It is disabled by default; "
            f"pass allow_restricted=True only after confirming your use complies with its terms."
        )
    return entry


def _view_from_dataset(ds: Any) -> str | None:
    lat = str(ds.get("ImageLaterality", "") or ds.get("Laterality", "") or "").strip().upper()
    pos = str(ds.get("ViewPosition", "") or "").strip().upper()
    if lat not in {"L", "R"}:
        return None
    if pos in {"CC", "XCC", "XCCL", "XCCM"}:
        return f"{lat}-CC"
    if pos in {"MLO", "ML", "LM"}:  # lateral views are a common MLO stand-in
        return f"{lat}-MLO"
    return None


def _dicom_to_array(ds: Any):
    import numpy as np

    arr = np.asarray(ds.pixel_array, dtype=np.float32)
    if arr.ndim == 3:  # multi-frame or RGB: take the first frame / average channels
        arr = arr.mean(axis=2) if arr.shape[-1] in (3, 4) else arr[0]
    if str(ds.get("PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr  # make dense tissue bright, as models expect
    return arr


def load_study(study_path: Path | str, required: tuple[str, ...] = VIEWS) -> dict[str, MgImage]:
    """Load mammography views from a DICOM file or a directory of DICOM files.

    Views are identified from ImageLaterality/Laterality + ViewPosition. If a
    view appears more than once the first file (sorted by path) wins. Raises
    MgInputError when any ``required`` view is missing.
    """
    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError("pydicom is not installed. Install with `pip install pydicom`.") from exc

    study_path = Path(study_path)
    if not study_path.exists():
        raise FileNotFoundError(f"input not found: {study_path}")
    files = [study_path] if study_path.is_file() else sorted(
        p for p in study_path.rglob("*") if p.is_file() and p.suffix.lower() in {".dcm", ""}
    )
    views: dict[str, MgImage] = {}
    for f in files:
        try:
            ds = pydicom.dcmread(str(f))
        except Exception:  # noqa: BLE001 - not a DICOM file
            continue
        modality = str(ds.get("Modality", "") or "").upper()
        if modality and modality != "MG":
            continue
        view = _view_from_dataset(ds)
        if view is None or view in views:
            continue
        views[view] = MgImage(view=view, pixels=_dicom_to_array(ds), source=str(f))
    missing = [v for v in required if v not in views]
    if missing:
        raise MgInputError(
            f"mammography study {study_path} is missing required view(s) {missing}; found {sorted(views)}"
        )
    return views


def resize(image, shape: tuple[int, int]):
    """Bilinear resize of a 2D array to ``shape`` (numpy only)."""
    import numpy as np

    image = np.asarray(image, dtype=np.float32)
    h, w = image.shape
    out_h, out_w = shape
    if (h, w) == (out_h, out_w):
        return image.copy()
    ys = np.linspace(0, h - 1, out_h, dtype=np.float32)
    xs = np.linspace(0, w - 1, out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = image[y0][:, x0] * (1 - wx) + image[y0][:, x1] * wx
    bottom = image[y1][:, x0] * (1 - wx) + image[y1][:, x1] * wx
    return (top * (1 - wy) + bottom * wy).astype(np.float32)


def standardize(image):
    """Zero-mean/unit-std normalization, as in the NYU preprocessing code."""
    import numpy as np

    image = np.asarray(image, dtype=np.float32)
    return (image - image.mean()) / max(float(image.std()), 1e-5)


def breast_bbox(image, threshold_fraction: float = 0.05) -> tuple[int, int, int, int]:
    """Bounding box (y0, x0, y1, x1; end-exclusive) of pixels above a background threshold."""
    import numpy as np

    image = np.asarray(image, dtype=np.float32)
    lo, hi = float(image.min()), float(image.max())
    mask = image > lo + threshold_fraction * (hi - lo)
    if not mask.any():
        return 0, 0, image.shape[0], image.shape[1]
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1


def resolve_repo(
    opts: dict[str, Any], env_var: str, git_url: str, default_dirname: str
) -> Path:
    """Locate a cloned upstream repo (opts['repo_dir'] > env var > optional auto-clone).

    Upstream NYU repos are not pip-installable: their code and weights ship in
    the git repository. Cloning only happens when ``auto_clone=True`` (or
    ``MEDIMG_MG_AUTO_CLONE=1``) so nothing is downloaded implicitly.
    """
    repo = opts.get("repo_dir") or os.environ.get(env_var)
    if repo:
        repo_path = Path(repo)
        if not repo_path.is_dir():
            raise FileNotFoundError(f"{env_var}/repo_dir points to a missing directory: {repo_path}")
        return repo_path
    auto = opts.get("auto_clone", os.environ.get("MEDIMG_MG_AUTO_CLONE") == "1")
    dest = Path(opts.get("clone_dir") or Path.home() / ".cache" / "medimg_kaggle" / default_dirname)
    if dest.is_dir():
        return dest
    if not auto:
        raise RuntimeError(
            f"Upstream repository not found. Clone it with `git clone --depth 1 {git_url} <dir>` "
            f"and pass repo_dir=<dir> (or set {env_var}), or pass auto_clone=True."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "clone", "--depth", "1", git_url, str(dest)])
    return dest
