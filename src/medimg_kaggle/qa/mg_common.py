"""Shared helpers for the mammography (MG) QA modules.

Loads a screening/diagnostic mammography study from DICOM and identifies the
four standard views (L-CC, R-CC, L-MLO, R-MLO) **strictly**:

* every DICOM file must be ``Modality=MG`` and share one non-empty
  ``PatientID`` and one ``StudyInstanceUID`` (mixed folders are rejected);
* only ``ViewPosition`` exactly ``CC`` or ``MLO`` with an unambiguous
  laterality (``ImageLaterality``/``Laterality`` = L or R, not conflicting)
  maps to a view. ML/LM, XCC*, spot/magnification views, duplicated views or
  conflicting laterality are rejected unless the caller selects explicitly
  (``view_overrides`` keyed by relative path or SOPInstanceUID, value a view
  or ``None`` to exclude) or opts in with ``ignore_nonstandard=True``.

Results only carry keyed pseudonyms (see ``medimg_kaggle.pseudonym``), never
paths, PatientID or UIDs, in the common-contract shape
``identity: {"patient_pseudo_id", "study_pseudo_id"}`` (docs/contrato_comun.md).
Also offers numpy preprocessing, a license gate
compatible with ``qa.license_audit`` and a safe ``torch.load``.

Tests only ever use synthetic data: never feed real patient data here.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .contract import IdentityError
from ..pseudonym import PREFIXES, pseudonymization_info, pseudonymize

#: The four standard screening views, in the order the NYU density model expects.
VIEWS = ("L-CC", "R-CC", "L-MLO", "R-MLO")
STANDARD_POSITIONS = {"CC", "MLO"}

#: license_flags that require an explicit opt-in before running a model.
RESTRICTED_FLAGS = ("non_commercial", "gated")
_TRUE = {"1", "true", "yes", "on"}


class MgInputError(ValueError):
    """Raised when a mammography study is missing views, mixed or ambiguous."""


class PatientMismatchError(MgInputError, IdentityError):
    """Raised when two studies that must belong to one patient do not (or cannot be verified)."""


class LicenseRestrictedError(PermissionError):
    """Raised when a model's weights are non-commercial/gated and no opt-in was given."""


@dataclass
class MgImage:
    view: str  # one of VIEWS
    pixels: Any  # 2D float32 numpy array (higher = denser tissue)
    image_id: str  # keyed pseudonym (``file-…``) of the path relative to the study


@dataclass
class MgStudy:
    views: dict[str, MgImage]
    patient_pseudo_id: str
    study_pseudo_id: str
    pseudonym_key_id: str
    excluded: int = 0  # non-standard images skipped via ignore_nonstandard / overrides
    study_date: str = field(default="", repr=False)  # in-memory only, never serialized

    def __getitem__(self, view: str) -> MgImage:
        return self.views[view]

    def __contains__(self, view: object) -> bool:
        return view in self.views

    def __iter__(self) -> Iterator[str]:
        return iter(self.views)

    def __len__(self) -> int:
        return len(self.views)

    def identity(self) -> dict[str, str]:
        """Common-contract identity block: exactly patient_pseudo_id / study_pseudo_id."""
        return {"patient_pseudo_id": self.patient_pseudo_id, "study_pseudo_id": self.study_pseudo_id}

    def export_ids(self) -> dict[str, Any]:
        """``identity`` + ``pseudonymization`` blocks to embed in result JSONs."""
        return {"identity": self.identity(),
                "pseudonymization": {**pseudonymization_info(), "key_id": self.pseudonym_key_id}}


# --- licenses ------------------------------------------------------------------


def _env_true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def check_model_license(
    model_id: str, allow_non_commercial: bool | None = None, allow_gated: bool | None = None
) -> dict[str, Any]:
    """Refuse ``non_commercial``/``gated`` weights unless explicitly allowed.

    Same contract as ``qa.license_audit.ensure_model_allowed`` (common): the
    ``allow_*`` arguments, or ``MEDIMG_ALLOW_NON_COMMERCIAL=1`` /
    ``MEDIMG_ALLOW_GATED=1`` when they are ``None``. Delegates to it when present.
    """
    try:
        from . import license_audit  # type: ignore[attr-defined]
    except ImportError:
        license_audit = None
    if license_audit is not None and hasattr(license_audit, "ensure_model_allowed"):
        try:
            license_audit.ensure_model_allowed(model_id, allow_non_commercial=allow_non_commercial,
                                               allow_gated=allow_gated)
        except PermissionError as exc:
            raise LicenseRestrictedError(str(exc)) from exc
        from ..catalog import get_model

        return get_model(model_id)

    from ..catalog import get_model

    entry = get_model(model_id)
    flags = set(entry.get("license_flags") or [])
    if allow_non_commercial is None:
        allow_non_commercial = _env_true("MEDIMG_ALLOW_NON_COMMERCIAL")
    if allow_gated is None:
        allow_gated = _env_true("MEDIMG_ALLOW_GATED")
    blocked = []
    if "non_commercial" in flags and not allow_non_commercial:
        blocked.append("non_commercial (set allow_non_commercial=True / MEDIMG_ALLOW_NON_COMMERCIAL=1)")
    if "gated" in flags and not allow_gated:
        blocked.append("gated (accept the upstream terms, then allow_gated=True / MEDIMG_ALLOW_GATED=1)")
    if blocked:
        sources = entry.get("license_source") or []
        raise LicenseRestrictedError(
            f"model {model_id!r} is disabled by default because its weight license is: "
            + "; ".join(blocked) + f". Sources: {', '.join(sources) or 'none recorded'}"
        )
    return entry


def license_opts(opts: dict[str, Any]) -> dict[str, Any]:
    return {"allow_non_commercial": opts.get("allow_non_commercial"), "allow_gated": opts.get("allow_gated")}


# --- safe weights loading ------------------------------------------------------


def _version_tuple(version: str) -> tuple[int, int]:
    parts = []
    for p in str(version).split("+")[0].split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts + [0] * (2 - len(parts)))  # type: ignore[return-value]


def safe_torch_load(torch: Any, path: Path | str, device: Any) -> Any:
    """``torch.load(..., weights_only=True)``; never falls back to full unpickling.

    Old torch without ``weights_only`` (< 1.13) is refused instead of
    executing arbitrary pickle code from a downloaded checkpoint.
    """
    version = getattr(torch, "__version__", None)
    if version is not None and _version_tuple(version) < (1, 13):
        raise RuntimeError(
            f"torch {version} does not support torch.load(weights_only=True); refusing to unpickle "
            f"weights. Upgrade to torch>=1.13."
        )
    try:
        return torch.load(str(path), map_location=device, weights_only=True)
    except TypeError as exc:
        if "weights_only" in str(exc):
            raise RuntimeError(
                "this torch.load does not accept weights_only=True; refusing to unpickle weights. "
                "Upgrade to torch>=1.13."
            ) from exc
        raise


# --- DICOM study loading -------------------------------------------------------


def _laterality(ds: Any) -> str | None:
    """L/R if unambiguous; None if missing, bilateral or conflicting."""
    vals = {str(ds.get(tag, "") or "").strip().upper() for tag in ("ImageLaterality", "Laterality")}
    vals.discard("")
    if len(vals) != 1:
        return None
    lat = vals.pop()
    return lat if lat in {"L", "R"} else None


def _classify(ds: Any) -> tuple[str | None, str]:
    """(view or None, human reason when None) using only exact CC/MLO."""
    lat = _laterality(ds)
    pos = str(ds.get("ViewPosition", "") or "").strip().upper()
    if lat is None:
        return None, "missing/ambiguous laterality"
    if pos not in STANDARD_POSITIONS:
        return None, f"non-standard ViewPosition {pos or '<empty>'!r}"
    return f"{lat}-{pos}", ""


def _dicom_to_array(ds: Any):
    import numpy as np

    arr = np.asarray(ds.pixel_array, dtype=np.float32)
    if arr.ndim == 3:  # multi-frame or RGB: take the first frame / average channels
        arr = arr.mean(axis=2) if arr.shape[-1] in (3, 4) else arr[0]
    if str(ds.get("PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr  # make dense tissue bright, as models expect
    return arr


def _dicom_files(study_path: Path) -> list[Path]:
    if study_path.is_file():
        return [study_path]
    return sorted(p for p in study_path.rglob("*") if p.is_file() and p.suffix.lower() in {".dcm", ""})


def _read_headers(study_path: Path) -> list[tuple[str, Path, Any]]:
    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError("pydicom is not installed. Install with `pip install pydicom`.") from exc
    out = []
    for f in _dicom_files(study_path):
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True)
        except Exception:  # noqa: BLE001 - not a DICOM file
            continue
        rel = f.name if study_path.is_file() else f.relative_to(study_path).as_posix()
        out.append((rel, f, ds))
    return out


def describe_study(study_path: Path | str) -> list[dict[str, Any]]:
    """LOCAL helper to build ``view_overrides``: lists files with their raw headers.

    Contains relative paths and UIDs: do not write its output to shared results.
    """
    rows = []
    for rel, _, ds in _read_headers(Path(study_path)):
        view, reason = _classify(ds)
        rows.append({"path": rel, "sop_instance_uid": str(ds.get("SOPInstanceUID", "") or ""),
                     "modality": str(ds.get("Modality", "") or ""),
                     "image_laterality": str(ds.get("ImageLaterality", "") or ""),
                     "laterality": str(ds.get("Laterality", "") or ""),
                     "view_position": str(ds.get("ViewPosition", "") or ""),
                     "auto_view": view, "reason": reason})
    return rows


def load_study(
    study_path: Path | str,
    required: tuple[str, ...] = VIEWS,
    view_overrides: dict[str, str | None] | None = None,
    ignore_nonstandard: bool = False,
) -> MgStudy:
    """Load and validate one MG study (see module docstring for the rules)."""
    import pydicom

    study_path = Path(study_path)
    if not study_path.exists():
        raise FileNotFoundError("mammography input not found")
    overrides = dict(view_overrides or {})
    bad = {k: v for k, v in overrides.items() if v is not None and v not in VIEWS}
    if bad:
        raise MgInputError(f"view_overrides values must be one of {VIEWS} or None, got {sorted(set(bad.values()))}")

    headers = _read_headers(study_path)
    if not headers:
        raise MgInputError("no readable DICOM files in the mammography input")

    modalities = {str(ds.get("Modality", "") or "").upper() for _, _, ds in headers}
    if modalities != {"MG"}:
        raise MgInputError(f"mammography input must contain only Modality=MG images, found {sorted(modalities)}")
    patients = {str(ds.get("PatientID", "") or "").strip() for _, _, ds in headers}
    studies = {str(ds.get("StudyInstanceUID", "") or "").strip() for _, _, ds in headers}
    if "" in patients or "" in studies:
        raise MgInputError("every image needs a non-empty PatientID and StudyInstanceUID to verify the study")
    if len(patients) != 1:
        raise MgInputError(f"input mixes {len(patients)} patients (PatientID); one study per folder is required")
    if len(studies) != 1:
        raise MgInputError(f"input mixes {len(studies)} studies (StudyInstanceUID); one study per folder is required")
    patient_id, study_uid = patients.pop(), studies.pop()

    selected: dict[str, list[tuple[str, Path, Any]]] = {}
    problems: list[str] = []
    excluded = 0
    for rel, f, ds in headers:
        sop = str(ds.get("SOPInstanceUID", "") or "")
        image_id = pseudonymize(rel, PREFIXES["file"])
        if rel in overrides or (sop and sop in overrides):
            view = overrides[rel] if rel in overrides else overrides[sop]
            if view is None:
                excluded += 1
                continue
        else:
            view, reason = _classify(ds)
            if view is None:
                if ignore_nonstandard:
                    excluded += 1
                    continue
                problems.append(f"{image_id}: {reason}")
                continue
        selected.setdefault(view, []).append((image_id, f, ds))

    dups = {v: [i for i, _, _ in items] for v, items in selected.items() if len(items) > 1}
    for v, ids in sorted(dups.items()):
        problems.append(f"view {v} appears {len(ids)} times ({', '.join(ids)})")
    if problems:
        raise MgInputError(
            "ambiguous mammography views; select explicitly with view_overrides "
            "(relative path or SOPInstanceUID -> view or None) or ignore_nonstandard=True "
            "(use mg_common.describe_study locally): " + "; ".join(problems)
        )
    missing = [v for v in required if v not in selected]
    if missing:
        raise MgInputError(f"mammography study is missing required view(s) {missing}; found {sorted(selected)}")

    views = {}
    for v, [(image_id, f, _)] in selected.items():
        views[v] = MgImage(view=v, pixels=_dicom_to_array(pydicom.dcmread(str(f))), image_id=image_id)
    study_date = str(headers[0][2].get("StudyDate", "") or "")
    return MgStudy(
        views={v: views[v] for v in VIEWS if v in views},
        patient_pseudo_id=pseudonymize(patient_id, PREFIXES["patient"]),
        study_pseudo_id=pseudonymize(study_uid, PREFIXES["study"]),
        pseudonym_key_id=pseudonymization_info()["key_id"],
        excluded=excluded,
        study_date=study_date,
    )


def study_opts(opts: dict[str, Any]) -> dict[str, Any]:
    return {"view_overrides": opts.get("view_overrides"), "ignore_nonstandard": bool(opts.get("ignore_nonstandard", False))}


# --- preprocessing ---------------------------------------------------------------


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
