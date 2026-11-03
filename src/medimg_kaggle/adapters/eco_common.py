"""Shared helpers for the ECO (ultrasound) adapters and QA modules.

Only numpy (and pydicom for DICOM inputs) are needed here; torch is imported
lazily by the adapters themselves. Nothing in this file downloads weights.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path
from typing import Any

#: Env var that opts in to models whose weights are not under a verified
#: permissive license (non-commercial, research-only, unlicensed or gated).
RESTRICTED_WEIGHTS_ENV = "MEDIMG_ALLOW_RESTRICTED_WEIGHTS"


#: Env var with the HMAC key for pseudonyms (same contract as
#: ``medimg_kaggle.qa.contract``). Without it an ephemeral per-process key is
#: used: pseudonyms are consistent within one run and unlinkable across runs.
PSEUDO_KEY_ENV = "MEDIMG_PSEUDO_KEY"
_EPHEMERAL_KEY = secrets.token_bytes(32)


def pseudonymize(value: Any, prefix: str) -> str | None:
    """Keyed, irreversible pseudonym ``<prefix>-<16 hex>`` (None/empty stays None).

    ``hmac(key, f"{prefix}:{value}", sha256)``: ``st`` for StudyInstanceUID,
    ``pt`` for PatientID, ``file`` for file paths. UIDs, PatientID and paths
    never leave the ECO modules in clear.
    """
    if value is None or str(value).strip() == "":
        return None
    env = os.environ.get(PSEUDO_KEY_ENV)
    key = env.encode("utf-8") if env else _EPHEMERAL_KEY
    digest = hmac.new(key, f"{prefix}:{str(value).strip()}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{prefix}-{digest[:16]}"


def file_pseudo_id(path: Path | str, root: Path | str | None = None) -> str | None:
    """``file-<hex>`` for ``path`` (relative to ``root`` when it is a folder, else the file name)."""
    path = Path(path)
    if root is not None and Path(root).is_dir():
        try:
            return pseudonymize(path.relative_to(root).as_posix(), "file")
        except ValueError:
            pass
    return pseudonymize(path.name, "file")


def weights_fingerprint(model_id: str, weights: Path | str | None) -> str:
    """``<model_id>:sha256-<16 hex>`` of the checkpoint content (read in chunks).

    Never includes the path or file name. ``injected-model`` when no weights
    file was used; ``sha256-unavailable`` if the file cannot be read.
    """
    if not weights:
        return f"{model_id}:injected-model"
    digest = hashlib.sha256()
    try:
        with open(weights, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return f"{model_id}:sha256-unavailable"
    return f"{model_id}:sha256-{digest.hexdigest()[:16]}"


class RestrictedWeightsError(PermissionError):
    """Raised when a model with restricted/unverified weight terms is used without opt-in."""


def require_restricted_opt_in(model_id: str, license_note: str, opts: dict[str, Any]) -> None:
    """Refuse to run unless the caller explicitly accepted the weight terms.

    Opt in with ``allow_restricted_weights=True`` or by setting
    ``MEDIMG_ALLOW_RESTRICTED_WEIGHTS=1`` (e.g. in a Kaggle job), after
    reading the license notes in ``models/catalog/eco.yaml``.
    """
    if opts.get("allow_restricted_weights") or os.environ.get(RESTRICTED_WEIGHTS_ENV) == "1":
        return
    raise RestrictedWeightsError(
        f"{model_id}: weights are not under a verified permissive license ({license_note}). "
        f"Disabled by default. Review models/catalog/eco.yaml:{model_id} and, if your use is "
        f"allowed, pass allow_restricted_weights=True or set {RESTRICTED_WEIGHTS_ENV}=1."
    )


def resolve_opt(opts: dict[str, Any], key: str, env: str) -> Any:
    """Return ``opts[key]`` or the env var fallback (used by Kaggle jobs)."""
    value = opts.get(key)
    if value is None:
        value = os.environ.get(env) or None
    return value


def first_dicom_file(path: Path) -> Path:
    """Return ``path`` if it is a file, else the first readable DICOM under it."""
    import pydicom

    path = Path(path)
    if not path.is_dir():
        return path
    for candidate in sorted(path.rglob("*")):
        if not candidate.is_file():
            continue
        try:
            pydicom.dcmread(str(candidate), stop_before_pixels=True)
        except Exception:  # noqa: BLE001
            continue
        return candidate
    raise FileNotFoundError("no readable DICOM file found in the input")


def load_frames(path: Path, acquisition: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Load an ultrasound image/cine as float32 ``(F, H, W, 3)`` plus info.

    Supports DICOM (single or multi-frame, grayscale or RGB), ``.npy``
    arrays (useful for synthetic tests) and, if OpenCV is installed, ``.avi``
    videos (EchoNet-Dynamic's own format). Returned info carries the source
    file and, when present, physical pixel spacing in mm, the frame rate and
    the ``BurnedInAnnotation`` value. With ``acquisition`` set, a DICOM
    input must be a single study and patient and the selected file must match
    that acquisition (see ``select_dicom``). The source file is reported only
    as a pseudonym (``source_pseudo_id``) and ``identity`` carries the
    pseudonymized study/patient plus its verification status.
    """
    import numpy as np

    path = Path(path)
    info: dict[str, Any] = {"pixel_spacing_mm": None, "frame_time_ms": None, "burned_in_annotation": None}
    suffix = path.suffix.lower()
    if suffix in (".npy", ".avi"):
        info["source_pseudo_id"] = file_pseudo_id(path)
        info["identity"] = unverified_identity()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".avi":
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("reading .avi needs OpenCV: `pip install opencv-python-headless`") from exc
        cap = cv2.VideoCapture(str(path))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if not frames:
            raise ValueError(f"no frames decoded from {info['source_pseudo_id']}")
        arr = np.stack(frames)
        info["frame_time_ms"] = 1000.0 / fps if fps else None
    else:
        import pydicom

        if acquisition:
            dcm_path, identity = select_dicom(path, acquisition)
        else:
            dcm_path = first_dicom_file(path)
            identity = study_identity(study_headers(path))
        ds = pydicom.dcmread(str(dcm_path))
        info["identity"] = identity
        info["burned_in_annotation"] = str(getattr(ds, "BurnedInAnnotation", "") or "").upper() or None
        arr = ds.pixel_array
        frames_n = int(getattr(ds, "NumberOfFrames", 1) or 1)
        photometric = str(getattr(ds, "PhotometricInterpretation", "") or "")
        if photometric.startswith("YBR"):
            try:
                from pydicom.pixels import convert_color_space
            except ImportError:  # pydicom < 3
                from pydicom.pixel_data_handlers.util import convert_color_space

            arr = convert_color_space(arr, photometric, "RGB")
        if frames_n == 1:
            arr = arr[None, ...]
        info["source_pseudo_id"] = file_pseudo_id(dcm_path, path)
        info["pixel_spacing_mm"] = dicom_pixel_spacing_mm(ds)
        ft = getattr(ds, "FrameTime", None)
        info["frame_time_ms"] = float(ft) if ft not in (None, "") else None

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:  # single grayscale frame
        arr = arr[None, ...]
    if arr.ndim == 3:  # (F, H, W) grayscale
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 4 or arr.shape[-1] not in (1, 3):
        raise ValueError(f"unsupported image shape {arr.shape} from {info.get('source_pseudo_id')}")
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr, info


def dicom_pixel_spacing_mm(ds: Any) -> tuple[float, float] | None:
    """(row, col) spacing in mm from PixelSpacing or the US region calibration."""
    spacing = getattr(ds, "PixelSpacing", None)
    if spacing is not None and len(spacing) == 2:
        return float(spacing[0]), float(spacing[1])
    regions = getattr(ds, "SequenceOfUltrasoundRegions", None)
    for region in regions or []:
        # Units code 3 = cm (DICOM PS3.3 C.8.5.5.1.15).
        if getattr(region, "PhysicalUnitsXDirection", None) == 3 and getattr(region, "PhysicalUnitsYDirection", None) == 3:
            dx = float(region.PhysicalDeltaX) * 10.0
            dy = float(region.PhysicalDeltaY) * 10.0
            return abs(dy), abs(dx)
    return None


def resize_bilinear(img: Any, out_h: int, out_w: int) -> Any:
    """Bilinear resize of ``(H, W)`` or ``(H, W, C)`` arrays in pure numpy."""
    import numpy as np

    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    if (h, w) == (out_h, out_w):
        return img.copy()
    ys = (np.arange(out_h) + 0.5) * h / out_h - 0.5
    xs = (np.arange(out_w) + 0.5) * w / out_w - 0.5
    ys = np.clip(ys, 0, h - 1)
    xs = np.clip(xs, 0, w - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    if img.ndim == 3:
        wy = wy[..., None]
        wx = wx[..., None]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bottom = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return top * (1 - wy) + bottom * wy


# --------------------------------------------------------------------------- weights


def safe_torch_load(path: Path | str, device: str = "cpu") -> Any:
    """``torch.load(..., weights_only=True)``: never unpickles arbitrary objects.

    Upstream EchoNet checkpoints also carry numpy scalars (``r2``, ``loss``);
    those exact numpy types are allow-listed via ``torch.serialization.safe_globals``
    when available, still with ``weights_only=True``.
    """
    import torch

    try:
        return torch.load(str(path), map_location=device, weights_only=True)
    except Exception as exc:  # noqa: BLE001 - pickle.UnpicklingError on non-allow-listed globals
        safe_globals = getattr(getattr(torch, "serialization", None), "safe_globals", None)
        if safe_globals is None:
            raise
        import numpy as np

        allowed = [np.dtype, getattr(np, "float64")]
        core = getattr(np, "_core", None) or getattr(np, "core", None)
        scalar = getattr(getattr(core, "multiarray", None), "scalar", None)
        if scalar is not None:
            allowed.append(scalar)
        dtypes = getattr(np, "dtypes", None)
        if dtypes is not None:
            allowed.extend(getattr(dtypes, n) for n in ("Float64DType", "Float32DType") if hasattr(dtypes, n))
        try:
            with safe_globals(allowed):
                return torch.load(str(path), map_location=device, weights_only=True)
        except Exception:  # noqa: BLE001
            raise exc from None


# --------------------------------------------------------------------------- acquisition / study


class AcquisitionError(ValueError):
    """Input is not the acquisition a model expects, or mixes several studies."""


#: Header text patterns per expected acquisition (matched upper-case).
ACQUISITIONS: dict[str, dict[str, Any]] = {
    "thyroid": {
        "body_parts": {"THYROID", "NECK", "THYROID GLAND"},
        "keywords": ("TIROID", "THYROID", "TIRO ", "THY "),
        "views": (),
        "multiframe": False,
    },
    "a4c": {
        "body_parts": {"HEART", "CHEST_HEART", "CARDIAC"},
        "keywords": ("ECHO", "CARDI", "ECOCARD", "TTE", "HEART", "CORAZ"),
        "views": ("A4C", "AP4", "4CH", "4 CH", "4-CH", "4 CAM", "4C ", "APICAL 4", "APICAL FOUR",
                  "FOUR CHAMBER", "FOUR-CHAMBER", "CUATRO CAM", "4 CAMARAS", "4 CÁMARAS"),
        "multiframe": True,
    },
}


def _header_text(ds: Any) -> str:
    parts = [str(getattr(ds, k, "") or "") for k in
             ("StudyDescription", "SeriesDescription", "ProtocolName", "ImageComments", "BodyPartExamined")]
    for item in getattr(ds, "ViewCodeSequence", None) or []:
        parts.append(str(getattr(item, "CodeMeaning", "") or ""))
    return " ".join(parts).upper() + " "


def acquisition_problems(ds: Any, acquisition: str) -> list[str]:
    """Reasons a DICOM header does NOT look like ``acquisition`` (empty = matches)."""
    spec = ACQUISITIONS[acquisition]
    problems: list[str] = []
    modality = str(getattr(ds, "Modality", "") or "").upper()
    if modality != "US":
        problems.append(f"Modality {modality or None!r} is not 'US'")
    text = _header_text(ds)
    body_part = str(getattr(ds, "BodyPartExamined", "") or "").upper()
    if body_part not in spec["body_parts"] and not any(k in text for k in spec["keywords"]):
        problems.append(f"no {acquisition} anatomy in BodyPartExamined/descriptions ({body_part or 'empty'})")
    if spec["views"] and not any(v in text for v in spec["views"]):
        problems.append("apical 4-chamber view not identified in ViewCodeSequence/descriptions")
    frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    if spec["multiframe"] and frames < 2:
        problems.append(f"single frame ({frames}); a cine loop is required")
    return problems


def study_headers(path: Path) -> list[tuple[Path, Any]]:
    """Headers of every readable DICOM under ``path`` (or the file itself)."""
    import pydicom

    path = Path(path)
    files = [path] if not path.is_dir() else sorted(p for p in path.rglob("*") if p.is_file())
    out = []
    for f in files:
        try:
            out.append((f, pydicom.dcmread(str(f), stop_before_pixels=True)))
        except Exception:  # noqa: BLE001
            continue
    if not out:
        raise FileNotFoundError("no readable DICOM file found in the input")
    return out


IDENTITY_FIELDS = (("StudyInstanceUID", "st", "study_pseudo_id"), ("PatientID", "pt", "patient_pseudo_id"))


def unverified_identity() -> dict[str, Any]:
    """Identity block for header-less inputs (``.npy``/``.avi``): nothing to verify."""
    return {"study_pseudo_id": None, "patient_pseudo_id": None, "status": "unverified", "missing": []}


def study_identity(headers: list[tuple[Path, Any]]) -> dict[str, Any]:
    """Check that all files share one StudyInstanceUID and one PatientID.

    Raises :class:`AcquisitionError` when non-empty values differ (mixed
    studies or patients). Empty/absent values are not ignored: they are listed
    in ``missing`` and ``status`` becomes ``"missing"`` (``"consistent"`` when
    every file carries both). Only pseudonyms (``st-...``/``pt-...``) are
    returned; values never appear in clear, not even in error messages.
    """
    out: dict[str, Any] = {"study_pseudo_id": None, "patient_pseudo_id": None, "status": "consistent",
                           "missing": []}
    for tag, prefix, key in IDENTITY_FIELDS:
        values = [str(getattr(ds, tag, "") or "").strip() for _, ds in headers]
        present = {v for v in values if v}
        if len(present) > 1:
            what = "studies" if prefix == "st" else "patients"
            raise AcquisitionError(f"input mixes {len(present)} {what} ({tag}); pass one study per case")
        n_empty = sum(1 for v in values if not v)
        if n_empty:
            out["missing"].append(f"{tag} empty in {n_empty}/{len(values)} file(s)")
            out["status"] = "missing"
        out[key] = pseudonymize(next(iter(present), None), prefix)
    return out


def identity_flags(identity: dict[str, Any] | None) -> list[str]:
    """Human-readable flags for an identity block that is not fully verified."""
    if not identity:
        return []
    if identity.get("status") == "missing":
        return ["identity not verified: " + "; ".join(identity["missing"])
                + " (cannot confirm a single study/patient)"]
    if identity.get("status") == "unverified":
        return ["identity not verified: input has no DICOM headers (StudyInstanceUID/PatientID)"]
    return []


def assert_single_study(headers: list[tuple[Path, Any]]) -> str | None:
    """Raise AcquisitionError on mixed studies/patients; return the study pseudonym."""
    return study_identity(headers)["study_pseudo_id"]


def select_dicom(path: Path, acquisition: str) -> tuple[Path, dict[str, Any]]:
    """Pick the first file of a single-study input that matches ``acquisition``.

    Returns ``(file, identity)`` (see :func:`study_identity`).
    """
    path = Path(path)
    headers = study_headers(path)
    identity = study_identity(headers)
    reasons = []
    for f, ds in headers:
        problems = acquisition_problems(ds, acquisition)
        if not problems:
            return f, identity
        reasons.append(f"{file_pseudo_id(f, path)}: {'; '.join(problems)}")
    raise AcquisitionError(f"no {acquisition} acquisition found in the input: " + " | ".join(reasons[:5]))


def check_acquisition(path: Path, acquisition: str, opts: dict[str, Any]) -> tuple[str | None, list[str]]:
    """Resolve the acquisition gate for an adapter run.

    Returns ``(acquisition_to_enforce_on_load, flags)``. DICOM inputs are
    validated from headers. Header-less inputs (``.npy``/``.avi``) need the
    caller to assert ``acquisition=<name>``. ``skip_acquisition_check=True``
    disables the gate but is recorded as a flag in the output.
    """
    if opts.get("skip_acquisition_check"):
        return None, [f"acquisition check SKIPPED by caller (expected {acquisition}); verify manually"]
    if Path(path).suffix.lower() in (".npy", ".avi"):
        asserted = opts.get("acquisition")
        if asserted != acquisition:
            raise AcquisitionError(
                f"{Path(path).suffix.lower()} input has no DICOM headers to verify a {acquisition} acquisition; "
                f"pass acquisition={acquisition!r} to assert it (or use DICOM input)"
            )
        return None, [f"acquisition asserted by caller ({acquisition}), not verified from headers"]
    return acquisition, []


def pixel_export_allowed(info: dict[str, Any]) -> bool:
    """False when the source declares burned-in annotation (possible PHI in pixels)."""
    return info.get("burned_in_annotation") != "YES"
