"""Adapters for the RX (plain radiograph) second-wave models.

Every heavy dependency (torch, transformers, ultralytics, pydicom, PIL) is
imported lazily, so this module imports fine in a bare environment and the
test-suite can exercise it with mocks and synthetic arrays only.

Model sources and weight licenses live in ``models/catalog/rx.yaml``. The
license gate (:func:`check_license`) uses the same option names and semantics
as the common contract (``qa/license_audit.ensure_model_allowed``): entries
with ``default_enabled: false`` need their id in ``enable_models``, weights
flagged ``non_commercial`` / ``gated`` need ``allow_non_commercial`` /
``allow_gated``. Each option falls back to its environment variable when not
given (``MEDIMG_ENABLE_MODELS``, ``MEDIMG_ALLOW_NON_COMMERCIAL``,
``MEDIMG_ALLOW_GATED``).

Results never contain local paths: loaded weights are reported as
``<format>:<catalog id>:sha256-<16 hex>`` (see :func:`weights_id`).

Common options accepted by the adapters below:

``model``
    An already-built model object (``torch.nn.Module``/TorchScript or any
    callable taking a ``(1, 1, H, W)`` float tensor). Skips weight loading.
``checkpoint``
    Path to a TorchScript file (``torch.jit.save``) that follows the output
    contract documented in each adapter. Only TorchScript is accepted: plain
    pickled ``torch.load`` checkpoints can execute arbitrary code.
``predict``
    A plain ``numpy -> numpy`` callable used instead of torch (handy for
    tests and for non-torch runtimes such as ONNX Runtime).
``device``
    ``"cpu"``/``"cuda"``; defaults to CUDA when available.
``enable_models``
    List of catalog ids allowed to run although they are ``default_enabled:
    false`` (every RX P2 entry, ``custom``-licensed ones included). Default:
    ``MEDIMG_ENABLE_MODELS`` (comma separated ids).
``allow_non_commercial`` / ``allow_gated``
    Additionally required for weights flagged ``non_commercial`` / ``gated``.
    Default: ``MEDIMG_ALLOW_NON_COMMERCIAL`` / ``MEDIMG_ALLOW_GATED``
    (``1``/``true``/``yes``/``on``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ..catalog import get_model
from .base import Adapter, RunResult

RESTRICTED_FLAGS = {"non_commercial", "gated"}
_TRUE = {"1", "true", "yes", "on"}

# --------------------------------------------------------------------------
# License gate (same option names/semantics as qa/license_audit in the common contract)
# --------------------------------------------------------------------------


class LicenseError(PermissionError):
    """Raised when a model may not run under the license gate."""


class LicenseNotAcceptedError(LicenseError):
    """Raised when restricted (non-commercial/gated) weights are used without opt-in."""


class ModelDisabledError(LicenseError):
    """Raised when a ``default_enabled: false`` entry runs without being listed in ``enable_models``."""


def _env_true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def _id_set(value: Any) -> set[str]:
    if isinstance(value, str):
        value = value.split(",")
    return {str(x).strip() for x in value if str(x).strip()}


def check_license(model_id: str, opts: dict[str, Any]) -> list[str]:
    """Return the catalog license flags; raise :class:`LicenseError` unless the model may run.

    * ``default_enabled`` false (or missing: fail-closed for RX) -> ``model_id``
      must be in ``enable_models`` (list of ids; default ``MEDIMG_ENABLE_MODELS``).
    * ``non_commercial`` -> ``allow_non_commercial`` (default ``MEDIMG_ALLOW_NON_COMMERCIAL``).
    * ``gated`` -> ``allow_gated`` (default ``MEDIMG_ALLOW_GATED``), after accepting the upstream terms.

    An option passed explicitly (not ``None``) overrides its environment variable.
    """
    entry = get_model(model_id)
    flags = list(entry.get("license_flags") or [])
    enable = opts.get("enable_models")
    enabled = _id_set(enable) if enable is not None else _id_set(os.environ.get("MEDIMG_ENABLE_MODELS", ""))
    allow_nc = opts.get("allow_non_commercial")
    allow_nc = _env_true("MEDIMG_ALLOW_NON_COMMERCIAL") if allow_nc is None else bool(allow_nc)
    allow_gated = opts.get("allow_gated")
    allow_gated = _env_true("MEDIMG_ALLOW_GATED") if allow_gated is None else bool(allow_gated)
    sources = entry.get("license_source") or "the catalog entry"
    if entry.get("default_enabled") is not True and model_id not in enabled:
        raise ModelDisabledError(
            f"{model_id!r} is default_enabled: false in models/catalog/rx.yaml (license_flags={flags}; "
            f"weights license: {entry.get('license_weights', 'unknown')}). Review {sources} and pass "
            f"enable_models=[{model_id!r}] (or MEDIMG_ENABLE_MODELS={model_id}) to run it."
        )
    blocked = []
    if "non_commercial" in flags and not allow_nc:
        blocked.append("non_commercial (allow_non_commercial=True / MEDIMG_ALLOW_NON_COMMERCIAL=1)")
    if "gated" in flags and not allow_gated:
        blocked.append("gated (accept the upstream terms, then allow_gated=True / MEDIMG_ALLOW_GATED=1)")
    if blocked:
        raise LicenseNotAcceptedError(
            f"Weights for {model_id!r} are restricted in models/catalog/rx.yaml "
            f"({entry.get('license_weights', 'unknown')}) and disabled by default. Review the terms "
            f"({sources}) and opt in: " + "; ".join(blocked) + "."
        )
    return flags


def weights_id(kind: str, model_id: str, path: Path | str | None = None) -> str:
    """Path-free identifier of the weights actually loaded.

    ``<kind>:<catalog id>:sha256-<first 16 hex of the sha256 of the file content>``.
    The full file content is hashed (streamed in 1 MiB chunks): RX checkpoints
    are tens to a few hundred MB, so reading them once is cheap next to loading
    them, and a content hash, unlike name+size, identifies the exact weights.
    Never includes the local path, file or folder name.
    """
    if path is None:
        return f"{kind}:{model_id}"
    return f"{kind}:{model_id}:sha256-{sha256_file(Path(path))[:16]}"


# --------------------------------------------------------------------------
# Image loading / preprocessing (numpy only)
# --------------------------------------------------------------------------


@dataclass
class RxImage:
    """A single 2-D grayscale radiograph plus the header facts modules need."""

    pixels: Any  # numpy float32 (H, W)
    #: (row, col) mm at the patient plane, set ONLY when calibrated (see _spacing).
    pixel_spacing_mm: tuple[float, float] | None = None
    spacing_source: str | None = None
    #: detector-plane / uncalibrated spacing, informative only (never used for mm thresholds).
    uncalibrated_spacing_mm: tuple[float, float] | None = None
    uncalibrated_spacing_source: str | None = None
    header: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _pick_file(path: Path) -> Path:
    if not path.is_dir():
        return path
    files = sorted(p for p in path.rglob("*") if p.is_file() and not p.name.endswith(".json"))
    dicoms = [p for p in files if p.suffix.lower() == ".dcm"]
    chosen = (dicoms or files or [None])[0]
    if chosen is None:
        raise FileNotFoundError("no files found in the input directory")
    return chosen


def _pair(value: Any) -> tuple[float, float] | None:
    try:
        if value is not None and len(value) >= 2:
            pair = (float(value[0]), float(value[1]))
            if pair[0] > 0 and pair[1] > 0:
                return pair
    except (TypeError, ValueError):
        pass
    return None


def _spacing(ds: Any, accept_estimated_magnification: bool = False) -> dict[str, Any]:
    """Classify the DICOM pixel spacing of a projection radiograph.

    Returns ``{"calibrated": (row, col) | None, "calibrated_source", "uncalibrated",
    "uncalibrated_source"}``. Only these count as calibrated (usable for mm thresholds):

    * ``PixelSpacing`` with ``PixelSpacingCalibrationType`` (0028,0A02) present
      (GEOMETRY / FIDUCIAL calibration to the patient plane);
    * ``ImagerPixelSpacing / EstimatedRadiographicMagnificationFactor`` when the
      caller opts in with ``accept_estimated_magnification=True``.

    ``ImagerPixelSpacing`` alone is at the detector plane (includes geometric
    magnification) and ``PixelSpacing`` without a calibration type is often
    just a copy of it: both are reported as uncalibrated only.
    """
    pixel = _pair(getattr(ds, "PixelSpacing", None))
    imager = _pair(getattr(ds, "ImagerPixelSpacing", None))
    cal_type = str(getattr(ds, "PixelSpacingCalibrationType", "") or "").strip()
    out: dict[str, Any] = {"calibrated": None, "calibrated_source": None,
                           "uncalibrated": None, "uncalibrated_source": None}
    if pixel and cal_type:
        out.update(calibrated=pixel, calibrated_source=f"PixelSpacing (PixelSpacingCalibrationType={cal_type})")
        return out
    try:
        magnification = float(getattr(ds, "EstimatedRadiographicMagnificationFactor", 0) or 0)
    except (TypeError, ValueError):
        magnification = 0.0
    if imager and magnification > 0 and accept_estimated_magnification:
        out.update(calibrated=(imager[0] / magnification, imager[1] / magnification),
                   calibrated_source=f"ImagerPixelSpacing/EstimatedRadiographicMagnificationFactor({magnification:g})")
        return out
    if pixel:
        out.update(uncalibrated=pixel, uncalibrated_source="PixelSpacing (no PixelSpacingCalibrationType)")
    elif imager:
        out.update(uncalibrated=imager, uncalibrated_source="ImagerPixelSpacing (detector plane, not magnification-corrected)")
    return out


def load_rx_image(input_path: Path | str, accept_estimated_magnification: bool = False) -> RxImage:
    """Load a radiograph from DICOM (file or directory), ``.npy`` or a PNG/JPEG.

    MONOCHROME1 DICOMs are inverted so that bone is always bright. Only the
    first file of a directory is read (a radiograph series is one image).
    """
    import numpy as np

    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError("input not found (path withheld from results)")
    path = _pick_file(input_path)
    suffix = path.suffix.lower()

    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        return RxImage(_to_gray(arr), source_path=path)

    if suffix in IMAGE_SUFFIXES:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required for PNG/JPEG inputs: `pip install pillow`.") from exc
        with Image.open(path) as im:
            arr = np.asarray(im)
        return RxImage(_to_gray(arr), source_path=path)

    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError("pydicom is not installed. Install with `pip install pydicom`.") from exc
    ds = pydicom.dcmread(str(path))
    arr = np.asarray(ds.pixel_array, dtype=np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = _to_gray(arr * slope + intercept)
    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    if photometric == "MONOCHROME1":
        arr = arr.max() - arr
    sp = _spacing(ds, accept_estimated_magnification)
    header = {
        "Modality": str(getattr(ds, "Modality", "")) or None,
        "BodyPartExamined": str(getattr(ds, "BodyPartExamined", "")) or None,
        "PatientSex": str(getattr(ds, "PatientSex", "")) or None,
        "PatientAge": str(getattr(ds, "PatientAge", "")) or None,
        "PhotometricInterpretation": photometric or None,
    }
    return RxImage(
        pixels=arr,
        pixel_spacing_mm=sp["calibrated"],
        spacing_source=sp["calibrated_source"],
        uncalibrated_spacing_mm=sp["uncalibrated"],
        uncalibrated_spacing_source=sp["uncalibrated_source"],
        header=header,
        source_path=path,
    )


def _to_gray(arr: Any) -> Any:
    import numpy as np

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):  # H, W, C
            arr = arr[..., :3].mean(axis=-1)
        elif arr.shape[0] == 1:
            arr = arr[0]
        else:  # multi-frame: take the first frame
            arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D radiograph, got shape {arr.shape}")
    return arr


def normalize01(arr: Any) -> Any:
    """Min-max scale to [0, 1] (constant images map to zeros)."""
    import numpy as np

    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def resize_bilinear(arr: Any, size: tuple[int, int]) -> Any:
    """Bilinear resize of a 2-D array to ``(height, width)`` using numpy only."""
    import numpy as np

    arr = np.asarray(arr, dtype=np.float32)
    h, w = arr.shape
    out_h, out_w = int(size[0]), int(size[1])
    if (h, w) == (out_h, out_w):
        return arr.copy()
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
    top = arr[y0][:, x0] * (1 - wx) + arr[y0][:, x1] * wx
    bottom = arr[y1][:, x0] * (1 - wx) + arr[y1][:, x1] * wx
    return (top * (1 - wy) + bottom * wy).astype(np.float32)


def prepare_input(img: RxImage, size: int | Sequence[int], scale: float = 1.0) -> Any:
    """Normalize to [0, scale] and resize to ``size`` (int = square)."""
    hw = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    return resize_bilinear(normalize01(img.pixels), hw) * float(scale)


# --------------------------------------------------------------------------
# Model loading / forward
# --------------------------------------------------------------------------


def _default_device(opts: dict[str, Any]) -> str:
    if opts.get("device"):
        return str(opts["device"])
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001 - torch missing or broken: cpu is the only option
        return "cpu"


def _to_numpy(out: Any) -> Any:
    import numpy as np

    if isinstance(out, (list, tuple)):
        out = out[0]
    if isinstance(out, dict):
        for key in ("logits", "heatmaps", "output", "out"):
            if key in out:
                out = out[key]
                break
        else:
            out = next(iter(out.values()))
    if hasattr(out, "detach"):
        out = out.detach().cpu().numpy()
    return np.asarray(out, dtype=np.float32)


def load_torchscript(checkpoint: Path | str, device: str) -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to load checkpoints: `pip install torch`.") from exc
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError("checkpoint not found (path withheld from results)")
    model = torch.jit.load(str(checkpoint), map_location=device)
    model.eval()
    return model


def build_predictor(model_id: str, opts: dict[str, Any]) -> tuple[Callable[[Any], Any], str]:
    """Return ``(predict(np.ndarray[H, W]) -> np.ndarray, source_description)``.

    Order of precedence: ``predict`` > ``model`` > ``checkpoint``. Raises a
    RuntimeError listing the catalog's candidate weights when none is given:
    these models have no single verified permissive checkpoint to download.
    """
    if opts.get("predict") is not None:
        fn = opts["predict"]
        return (lambda arr: _to_numpy(fn(arr))), "predict-callable"

    device = _default_device(opts)
    model = opts.get("model")
    source = "in-memory model"
    if model is None:
        checkpoint = opts.get("checkpoint")
        if not checkpoint:
            entry = get_model(model_id)
            raise RuntimeError(
                f"No weights given for {model_id!r}. Pass checkpoint=<TorchScript file> "
                f"(or model=/predict=). Candidate upstream weights: {entry.get('weights_source', 'unknown')}. "
                f"Check their license first: {entry.get('license_weights', 'unknown')}."
            )
        model = load_torchscript(checkpoint, device)
        source = weights_id("torchscript", model_id, checkpoint)
    elif hasattr(model, "to"):
        model.to(device)

    def _predict(arr: Any) -> Any:
        import numpy as np
        import torch

        tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        tensor = tensor.unsqueeze(0).unsqueeze(0).float().to(device)
        with torch.no_grad():
            out = model(tensor)
        return _to_numpy(out)

    return _predict, source


def softmax(x: Any) -> Any:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def sigmoid(x: Any) -> Any:
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def _write_json(output_dir: Path, name: str, payload: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return path


# --------------------------------------------------------------------------
# Classifiers
# --------------------------------------------------------------------------

#: RANZCR CLiP label order (Kaggle "ranzcr-clip-catheter-line-classification").
RANZCR_LABELS = [
    "ETT - Abnormal",
    "ETT - Borderline",
    "ETT - Normal",
    "NGT - Abnormal",
    "NGT - Borderline",
    "NGT - Incompletely Imaged",
    "NGT - Normal",
    "CVC - Abnormal",
    "CVC - Borderline",
    "CVC - Normal",
    "Swan Ganz Catheter Present",
]


class TubesLinesAdapter(Adapter):
    """ETT/NGT/CVC position classifier following the RANZCR CLiP label contract.

    Checkpoint contract: input ``(1, 1, S, S)`` float in [0, 1] (``input_size``,
    default 512); output 11 logits in :data:`RANZCR_LABELS` order (override
    with ``labels=``; pass ``outputs_are_probabilities=True`` if already sigmoid).
    """

    model_id = "tube_line_position"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        flags = check_license(self.model_id, opts)
        img = load_rx_image(input_path)
        predict, source = build_predictor(self.model_id, opts)
        labels = list(opts.get("labels") or RANZCR_LABELS)
        raw = predict(prepare_input(img, opts.get("input_size", 512))).reshape(-1)
        if raw.size != len(labels):
            raise ValueError(f"model returned {raw.size} outputs, expected {len(labels)} ({labels})")
        probs = raw if opts.get("outputs_are_probabilities") else sigmoid(raw)
        probabilities = {k: round(float(v), 4) for k, v in zip(labels, probs)}
        payload = {"probabilities": probabilities, "weights": source, "license_flags": flags}
        path = _write_json(Path(output_dir), "tubes_lines.json", payload)
        return RunResult(path, payload)


class KneeKLAdapter(Adapter):
    """Kellgren-Lawrence grade (0-4) classifier on a single-knee radiograph crop.

    Checkpoint contract: input ``(1, 1, S, S)`` float in [0, 1] (``input_size``,
    default 224); output 5 logits for KL 0..4.
    """

    model_id = "knee_kl_rx"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        import numpy as np

        flags = check_license(self.model_id, opts)
        img = load_rx_image(input_path)
        predict, source = build_predictor(self.model_id, opts)
        raw = predict(prepare_input(img, opts.get("input_size", 224))).reshape(-1)
        if raw.size != 5:
            raise ValueError(f"KL model must return 5 outputs (grades 0-4), got {raw.size}")
        probs = raw / raw.sum() if opts.get("outputs_are_probabilities") else softmax(raw)
        payload = {
            "kl_probabilities": {str(g): round(float(p), 4) for g, p in enumerate(probs)},
            "kl_grade": int(np.argmax(probs)),
            "kl_expected": round(float(np.dot(np.arange(5), probs)), 3),
            "weights": source,
            "license_flags": flags,
        }
        path = _write_json(Path(output_dir), "knee_kl.json", payload)
        return RunResult(path, payload)


class ArtifactIntegrityError(RuntimeError):
    """Raised when a downloaded model snapshot does not match its pinned hashes."""


COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
#: Files that can carry code or weights; every one of them must be hash-pinned.
PINNED_SUFFIXES = (".py", ".json", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".pkl", ".npz")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_snapshot(local_dir: Path, expected: dict[str, str]) -> dict[str, str]:
    """Check every code/weight/config file of a snapshot against ``expected`` sha256.

    Fails closed: unexpected files (not in the audited list), missing files and
    hash mismatches all raise :class:`ArtifactIntegrityError`. Also rejects a
    ``config.json`` ``auto_map`` that pulls remote code from another repo
    (``"other/repo--module.Class"``), which the local hashes would not cover.
    """
    if not expected:
        raise ArtifactIntegrityError("no artifact_sha256 given: refusing to load unaudited remote code/weights")
    local_dir = Path(local_dir)
    actual: dict[str, str] = {}
    for f in sorted(local_dir.rglob("*")):
        rel = f.relative_to(local_dir)
        if not f.is_file() or rel.parts[0].startswith("."):  # skip .cache/.git metadata
            continue
        if f.suffix.lower() in PINNED_SUFFIXES:
            actual[rel.as_posix()] = sha256_file(f)
    expected = {k: str(v).lower() for k, v in expected.items()}
    problems = []
    unexpected = sorted(set(actual) - set(expected))
    missing = sorted(set(expected) - set(actual))
    mismatched = sorted(k for k in expected if k in actual and actual[k] != expected[k])
    if unexpected:
        problems.append(f"unpinned files: {unexpected}")
    if missing:
        problems.append(f"missing files: {missing}")
    if mismatched:
        problems.append(f"sha256 mismatch: {mismatched}")
    if problems:
        raise ArtifactIntegrityError("snapshot failed verification: " + "; ".join(problems))
    config = local_dir / "config.json"
    if config.exists():
        auto_map = json.loads(config.read_text(encoding="utf-8")).get("auto_map") or {}
        refs = [v for vals in auto_map.values() for v in (vals if isinstance(vals, list) else [vals])]
        if any(isinstance(v, str) and "--" in v for v in refs):
            raise ArtifactIntegrityError(f"config.json auto_map references code in another repo: {refs}")
    return actual


class BoneAgeAdapter(Adapter):
    """RSNA bone age regression via the ``ianpan/bone-age`` HF model.

    Follows the model card: ``x = model.preprocess(img)``, then ``model(x, female)``
    returns bone age in months. ``sex`` (``"F"``/``"M"``) is required: from opts
    or DICOM PatientSex.

    The model needs ``trust_remote_code`` (it executes ``modeling.py`` from the
    repo), so loading from the Hub is fail-closed:

    * ``revision`` must be a full 40-hex commit SHA (opts or catalog
      ``hf_revision``) - branch/tag names are mutable and are rejected;
    * the snapshot is downloaded to disk first and every code/config/weight
      file must match ``artifact_sha256`` (opts or catalog) - see
      :func:`verify_snapshot`;
    * only then is it loaded with ``local_files_only=True``.
    """

    model_id = "rsna_bone_age"
    default_repo = "ianpan/bone-age"

    def _load(self, opts: dict[str, Any]) -> tuple[Any, str]:
        if opts.get("model") is not None:
            return opts["model"], "in-memory model"
        entry = get_model(self.model_id)
        repo = opts.get("hf_repo") or entry.get("hf_repo") or self.default_repo
        revision = str(opts.get("revision") or entry.get("hf_revision") or "").strip().lower()
        if not COMMIT_SHA_RE.match(revision):
            raise ValueError(
                "trust_remote_code is only allowed with revision= pinned to an audited full 40-character "
                f"commit SHA of {repo} (got {revision or 'none'!r}); set it in opts or catalog hf_revision."
            )
        expected = opts.get("artifact_sha256") or entry.get("artifact_sha256") or {}
        if not expected:
            raise ArtifactIntegrityError(
                f"no artifact_sha256 for {repo}@{revision}: pin the sha256 of every file of the audited snapshot "
                "(opts artifact_sha256= or catalog artifact_sha256)"
            )
        try:
            from huggingface_hub import snapshot_download
            from transformers import AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "transformers/huggingface_hub are not installed. Install with "
                "`pip install transformers huggingface_hub timm albumentations torch` "
                "(see models/catalog/rx.yaml:rsna_bone_age)."
            ) from exc
        local_dir = Path(snapshot_download(repo, revision=revision, local_dir=opts.get("cache_dir")))
        verify_snapshot(local_dir, expected)
        model = AutoModel.from_pretrained(str(local_dir), trust_remote_code=True, local_files_only=True)
        return model.eval(), f"hf:{repo}@{revision}"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        import numpy as np

        flags = check_license(self.model_id, opts)
        img = load_rx_image(input_path)
        sex = (opts.get("sex") or img.header.get("PatientSex") or "").strip().upper()[:1]
        if sex not in {"F", "M"}:
            raise ValueError("bone age needs the patient's sex: pass sex='F'|'M' (or keep DICOM PatientSex)")
        female = 1 if sex == "F" else 0
        uint8 = (normalize01(img.pixels) * 255.0).astype(np.uint8)

        if opts.get("predict") is not None:
            months = float(np.asarray(opts["predict"](uint8, female)).reshape(-1)[0])
            source = "predict-callable"
        else:
            model, source = self._load(opts)  # pin/hash checks run before any torch import

            import torch

            device = _default_device(opts)
            x = model.preprocess(uint8) if hasattr(model, "preprocess") else uint8
            x = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).unsqueeze(0).float().to(device)
            if hasattr(model, "to"):
                model.to(device)
            with torch.no_grad():
                out = model(x, torch.tensor([female]).to(device))
            months = float(_to_numpy(out).reshape(-1)[0])

        payload = {
            "bone_age_months": round(months, 2),
            "bone_age_years": round(months / 12.0, 2),
            "sex": sex,
            "weights": source,
            "license_flags": flags,
            "note": "Model card reports MAE ~4.2 months with its crop + histogram-matching pipeline; "
            "uncropped inputs may be less accurate.",
        }
        path = _write_json(Path(output_dir), "bone_age.json", payload)
        return RunResult(path, payload)


class FractureYoloAdapter(Adapter):
    """Fracture detection with an Ultralytics YOLOv8 model trained on GRAZPEDWRI-DX.

    Needs ``weights=<path to .pt>`` (e.g. downloaded from the HF repo listed in
    the catalog) or an injected ``model`` exposing Ultralytics' ``predict``.
    Ultralytics is AGPL-3.0: review that before distributing derived services.
    """

    model_id = "fracture_detection_rx"

    def _load(self, opts: dict[str, Any]) -> tuple[Any, str]:
        if opts.get("model") is not None:
            return opts["model"], "in-memory model"
        weights = opts.get("weights")
        if not weights and opts.get("hf_repo") and opts.get("hf_filename"):
            from huggingface_hub import hf_hub_download

            weights = hf_hub_download(opts["hf_repo"], opts["hf_filename"], revision=opts.get("revision"))
        if not weights:
            entry = get_model(self.model_id)
            raise RuntimeError(
                f"No YOLO weights given. Pass weights=<file.pt> (or hf_repo= + hf_filename=). "
                f"Candidates: {entry.get('weights_source')}"
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("ultralytics is not installed: `pip install ultralytics`.") from exc
        if not Path(weights).exists():
            raise FileNotFoundError("YOLO weights not found (path withheld from results)")
        return YOLO(str(weights)), weights_id("yolo", self.model_id, weights)

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        import numpy as np

        flags = check_license(self.model_id, opts)
        img = load_rx_image(input_path)
        model, source = self._load(opts)
        rgb = np.repeat((normalize01(img.pixels) * 255.0).astype(np.uint8)[..., None], 3, axis=-1)
        conf = float(opts.get("conf", 0.25))
        results = model.predict(rgb, conf=conf, imgsz=int(opts.get("imgsz", 640)), verbose=False)
        detections: list[dict[str, Any]] = []
        for res in results:
            names = getattr(res, "names", {}) or {}
            boxes = res.boxes
            cls = _to_numpy(boxes.cls).reshape(-1)
            scores = _to_numpy(boxes.conf).reshape(-1)
            xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
            for c, s, b in zip(cls, scores, xyxy):
                detections.append(
                    {
                        "label": str(names.get(int(c), int(c))),
                        "confidence": round(float(s), 4),
                        "box_xyxy": [round(float(v), 1) for v in b],
                    }
                )
        detections.sort(key=lambda d: -d["confidence"])
        payload = {"detections": detections, "conf_threshold": conf, "weights": source, "license_flags": flags}
        path = _write_json(Path(output_dir), "fracture_detections.json", payload)
        return RunResult(path, payload)


# --------------------------------------------------------------------------
# Landmark models (Cobb / leg length / acetabular index)
# --------------------------------------------------------------------------


def decode_landmarks(raw: Any, image_shape: tuple[int, int], input_shape: tuple[int, int]) -> list[list[float]]:
    """Convert a landmark model output to pixel ``[x, y]`` in the original image.

    Accepts heatmaps ``(K, h, w)`` (argmax per channel, rescaled from the
    heatmap grid) or coordinates ``(K, 2)`` normalized to [0, 1] as ``(x, y)``.
    """
    import numpy as np

    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim == 4 and raw.shape[0] == 1:
        raw = raw[0]
    H, W = image_shape
    if raw.ndim == 3:
        k, h, w = raw.shape
        flat = raw.reshape(k, -1).argmax(axis=1)
        ys, xs = np.divmod(flat, w)
        return [[float((x + 0.5) * W / w), float((y + 0.5) * H / h)] for x, y in zip(xs, ys)]
    raw = raw.reshape(-1, 2)
    return [[float(x * W), float(y * H)] for x, y in raw]


class LandmarkAdapter(Adapter):
    """Generic radiograph landmark detector (TorchScript heatmap/coordinate model).

    Checkpoint contract: input ``(1, 1, H, W)`` in [0, 1] (``input_size``,
    default 512 or ``[H, W]``); output ``(K, h, w)`` heatmaps or ``(K, 2)``
    normalized ``(x, y)``, channel order as documented by the calling QA
    module (``names``).
    """

    def __init__(self, model_id: str):
        self.model_id = model_id

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        flags = check_license(self.model_id, opts)
        img = load_rx_image(input_path, bool(opts.get("accept_estimated_magnification")))
        size = opts.get("input_size", 512)
        hw = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        predict, source = build_predictor(self.model_id, opts)
        raw = predict(prepare_input(img, hw))
        points = decode_landmarks(raw, img.pixels.shape, hw)
        names = opts.get("names")
        if names is not None and len(names) != len(points):
            raise ValueError(f"model returned {len(points)} landmarks, expected {len(names)}")
        payload = {
            "landmarks": dict(zip(names, points)) if names else points,
            "pixel_spacing_mm": list(img.pixel_spacing_mm) if img.pixel_spacing_mm else None,
            "spacing_source": img.spacing_source,
            "uncalibrated_spacing_mm": list(img.uncalibrated_spacing_mm) if img.uncalibrated_spacing_mm else None,
            "uncalibrated_spacing_source": img.uncalibrated_spacing_source,
            "image_shape": list(img.pixels.shape),
            "weights": source,
            "license_flags": flags,
        }
        path = _write_json(Path(output_dir), f"{self.model_id}_landmarks.json", payload)
        return RunResult(path, payload)


#: catalog id -> adapter factory, merged into adapters.get_adapter's registry.
RX_ADAPTERS: dict[str, Callable[[], Adapter]] = {
    "tube_line_position": TubesLinesAdapter,
    "knee_kl_rx": KneeKLAdapter,
    "rsna_bone_age": BoneAgeAdapter,
    "fracture_detection_rx": FractureYoloAdapter,
    "cobb_angle_rx": lambda: LandmarkAdapter("cobb_angle_rx"),
    "leg_length_rx": lambda: LandmarkAdapter("leg_length_rx"),
    "ped_acetabular_rx": lambda: LandmarkAdapter("ped_acetabular_rx"),
}
