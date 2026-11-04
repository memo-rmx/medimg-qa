"""Adapter for EchoNet-Dynamic EF regression (github.com/echonet/dynamic).

Reproduces the upstream inference path of ``echonet.utils.video``: a
torchvision ``r2plus1d_18`` with a single-output ``fc`` head, fed clips of
``frames`` (32) frames sampled every ``period`` (2) frames from a 112x112
apical-4-chamber video, with the EF estimate averaged over all clips
(upstream's test-time "all clips" mode).

Normalization: upstream normalizes with the per-channel mean/std of the
**training split** (``echonet.utils.get_mean_and_std(Echo(split="train"))``)
and does not store them in the checkpoint nor publish them. This adapter
therefore requires those statistics explicitly (``mean``/``std`` options,
``MEDIMG_ECHONET_MEAN``/``MEDIMG_ECHONET_STD``, a ``<weights>.norm.json``
sidecar, or ``mean``/``std`` keys in the checkpoint) and refuses to fall
back to the evaluated cine's own statistics.

LICENSE: the upstream code is "all rights reserved" (no redistribution or
use without written permission) and the released checkpoint
``r2plus1d_18_32_2_pretrained.pt`` has no separate license; the training
data is under a non-commercial research DUA. This is recorded as
information only (``license_note`` / ``license_notices`` in the output;
licenses never block a run). The adapter never downloads weights: pass a local ``weights`` path (or set
``MEDIMG_ECHONET_WEIGHTS``).

torch/torchvision are imported lazily, so this module imports without them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator

from .base import Adapter, RunResult
from .eco_common import (
    check_acquisition,
    identity_flags,
    license_notices,
    load_frames,
    pixel_export_allowed,
    resize_bilinear,
    resolve_opt,
    safe_torch_load,
    weights_fingerprint,
)

UPSTREAM = "https://github.com/echonet/dynamic"
WEIGHTS_URL = "https://github.com/douyang/EchoNetDynamic/releases/download/v1.0.0/r2plus1d_18_32_2_pretrained.pt"
LICENSE_NOTE = "upstream code all-rights-reserved; checkpoint without explicit license; data under non-commercial DUA"

INPUT_SIZE = 112
#: Upstream initializes fc.bias to the training-set mean EF (55.6%).
EF_BIAS_INIT = 55.6
#: Physiologically plausible LVEF range; values outside are flagged.
PLAUSIBLE_EF = (5.0, 90.0)


class NormalizationError(ValueError):
    """Training-set mean/std for the checkpoint are not available."""


def ef_category(ef: float) -> str:
    """Heart-failure LVEF category (ESC/ACC-AHA style cut-offs)."""
    if ef <= 40.0:
        return "reduced (<=40%)"
    if ef < 50.0:
        return "mildly reduced (41-49%)"
    return "preserved (>=50%)"


def _triplet(value: Any, name: str) -> list[float]:
    if isinstance(value, str):
        value = [v for v in value.replace(";", ",").split(",") if v.strip()]
    try:
        vals = [float(v) for v in (value if hasattr(value, "__iter__") else [value])]
    except (TypeError, ValueError) as exc:
        raise NormalizationError(f"{name} must be 1 or 3 numbers, got {value!r}") from exc
    if len(vals) == 1:
        vals = vals * 3
    if len(vals) != 3:
        raise NormalizationError(f"{name} must be 1 or 3 numbers, got {value!r}")
    if name == "std" and any(v <= 0 for v in vals):
        raise NormalizationError(f"std must be > 0, got {vals}")
    return vals


def resolve_normalization(opts: dict[str, Any], weights: str | None = None,
                          checkpoint: Any = None) -> tuple[list[float], list[float], str]:
    """Training-set ``(mean, std, source)`` for the checkpoint, or NormalizationError.

    Precedence: explicit ``mean``/``std`` opts, ``MEDIMG_ECHONET_MEAN``/``_STD``
    env vars, ``<weights>.norm.json`` sidecar (``{"mean": [...], "std": [...]}``),
    then ``mean``/``std`` keys inside the checkpoint dict.
    """
    if opts.get("mean") is not None and opts.get("std") is not None:
        return _triplet(opts["mean"], "mean"), _triplet(opts["std"], "std"), "options"
    env_mean, env_std = os.environ.get("MEDIMG_ECHONET_MEAN"), os.environ.get("MEDIMG_ECHONET_STD")
    if env_mean and env_std:
        return _triplet(env_mean, "mean"), _triplet(env_std, "std"), "env"
    if weights:
        sidecar = Path(str(weights) + ".norm.json")
        if sidecar.exists():
            data = json.loads(sidecar.read_text())
            return _triplet(data["mean"], "mean"), _triplet(data["std"], "std"), "<weights>.norm.json"
    if isinstance(checkpoint, dict) and checkpoint.get("mean") is not None and checkpoint.get("std") is not None:
        mean, std = checkpoint["mean"], checkpoint["std"]
        to_list = (lambda v: v.tolist() if hasattr(v, "tolist") else v)
        return _triplet(to_list(mean), "mean"), _triplet(to_list(std), "std"), "checkpoint"
    raise NormalizationError(
        "EchoNet-Dynamic needs the TRAINING-set per-channel mean/std used with this checkpoint "
        "(upstream computes them with echonet.utils.get_mean_and_std on split='train' and does not "
        "save them). Pass mean=/std=, set MEDIMG_ECHONET_MEAN/MEDIMG_ECHONET_STD (e.g. '<r>,<g>,<b>'), "
        "or add '<weights>.norm.json'. Per-video normalization is not used."
    )


def preprocess_video(frames: Any, mean: Any, std: Any) -> Any:
    """``(F, H, W, 3)`` -> ``(3, F, 112, 112)`` normalized with the given training stats."""
    import numpy as np

    if mean is None or std is None:
        raise NormalizationError("preprocess_video requires the training-set mean and std")
    frames = np.asarray(frames, dtype=np.float32)
    if frames.max() <= 1.0:  # accept [0, 1] inputs; upstream works on 0-255 values
        frames = frames * 255.0
    video = np.empty((3, frames.shape[0], INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    for i, f in enumerate(frames):
        video[:, i] = resize_bilinear(f, INPUT_SIZE, INPUT_SIZE).transpose(2, 0, 1)
    mean = np.asarray(_triplet(mean, "mean"), dtype=np.float32).reshape(3, 1, 1, 1)
    std = np.asarray(_triplet(std, "std"), dtype=np.float32).reshape(3, 1, 1, 1)
    video -= mean
    video /= std
    return video


def clip_starts(n_frames: int, frames: int = 32, period: int = 2, clip_stride: int = 1,
                max_clips: int | None = None) -> Any:
    """Clip start indices like upstream (after zero-padding to ``frames * period``)."""
    import numpy as np

    f = max(n_frames, frames * period)
    starts = np.arange(0, f - (frames - 1) * period, max(1, clip_stride))
    if max_clips is not None and len(starts) > max_clips:
        starts = starts[np.linspace(0, len(starts) - 1, max_clips).round().astype(int)]
    return starts


def iter_clip_batches(video: Any, frames: int = 32, period: int = 2, clip_stride: int = 1,
                      max_clips: int | None = None, batch_size: int = 16) -> Iterator[tuple[Any, Any]]:
    """Yield ``(starts, clips)`` with ``clips`` shaped ``(<=batch_size, 3, frames, H, W)``.

    Only one batch of clips is materialized at a time; short videos are
    zero-padded (zeros = mean color after normalization), as upstream does.
    """
    import numpy as np

    c, f, h, w = video.shape
    needed = frames * period
    if f < needed:
        video = np.concatenate([video, np.zeros((c, needed - f, h, w), video.dtype)], axis=1)
    starts = clip_starts(f, frames, period, clip_stride, max_clips)
    offsets = period * np.arange(frames)
    batch_size = max(1, int(batch_size))
    for i in range(0, len(starts), batch_size):
        chunk = starts[i:i + batch_size]
        yield chunk, np.stack([video[:, s + offsets] for s in chunk])


def build_model(state: dict[str, Any], device: str = "cpu") -> Any:
    """Build upstream's r2plus1d_18 EF regressor from a loaded state dict."""
    import torch
    import torchvision

    model = torchvision.models.video.r2plus1d_18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model.fc.bias.data[0] = EF_BIAS_INIT
    # Upstream saves from nn.DataParallel, so keys carry a "module." prefix.
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    model.to(device)
    model.eval()
    return model


def load_checkpoint(weights_path: Path | str, device: str = "cpu") -> tuple[dict[str, Any], dict[str, Any]]:
    """``(state_dict, checkpoint_dict)`` via ``torch.load(weights_only=True)``."""
    checkpoint = safe_torch_load(weights_path, device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"], checkpoint
    return checkpoint, {}


class EchoNetDynamicAdapter(Adapter):
    """Estimates LVEF (%) from an apical-4-chamber echo cine."""

    model_id = "echonet_dynamic"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        import numpy as np

        input_path = Path(input_path)
        output_dir = Path(output_dir)
        if not input_path.exists():
            raise FileNotFoundError("input not found")

        model = opts.get("model")
        weights = resolve_opt(opts, "weights", "MEDIMG_ECHONET_WEIGHTS")
        if model is None:
            if not weights:
                raise RuntimeError(
                    "echonet_dynamic needs a local checkpoint: pass weights=<path> or set "
                    f"MEDIMG_ECHONET_WEIGHTS (upstream release: {WEIGHTS_URL}); nothing is downloaded."
                )
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - exercised via mocks in tests
            raise RuntimeError("torch/torchvision are not installed: `pip install torch torchvision`.") from exc

        enforce, flags = check_acquisition(input_path, "a4c", opts)
        device = opts.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")

        state = checkpoint = None
        if model is None:
            state, checkpoint = load_checkpoint(weights, device)
        mean, std, norm_source = resolve_normalization(opts, weights, checkpoint)
        frames_per_clip = int(opts.get("frames") or (checkpoint or {}).get("frames") or 32)
        period = int(opts.get("period") or (checkpoint or {}).get("period") or 2)
        batch_size = int(opts.get("batch_size", 16))

        raw, info = load_frames(input_path, acquisition=enforce)
        if raw.shape[0] < 2:
            raise ValueError(f"EF needs a cine loop; got {raw.shape[0]} frame(s) from {info.get('source_pseudo_id')}")
        n_frames = int(raw.shape[0])
        flags.extend(identity_flags(info.get("identity")))
        video = preprocess_video(raw, mean, std)
        del raw

        if model is None:
            model = build_model(state, device)
        preds: list[float] = []
        starts: list[int] = []
        with torch.no_grad():
            for chunk, clips in iter_clip_batches(video, frames_per_clip, period, int(opts.get("clip_stride", 1)),
                                                  opts.get("max_clips"), batch_size):
                out = model(torch.from_numpy(np.ascontiguousarray(clips)).float().to(device))
                preds.extend(float(v) for v in np.asarray(out.detach().cpu().numpy()).reshape(-1))
                starts.extend(int(s) for s in chunk)

        ef = float(np.mean(preds))
        ef_sd = float(np.std(preds))
        if not PLAUSIBLE_EF[0] <= ef <= PLAUSIBLE_EF[1]:
            flags.append(f"EF {ef:.1f}% outside plausible range {PLAUSIBLE_EF}: check view/input")
        if ef_sd > 7.5:
            flags.append(f"high clip-to-clip variability (SD {ef_sd:.1f} points): low confidence")
        if n_frames < frames_per_clip * period:
            flags.append(f"short cine ({n_frames} frames < {frames_per_clip * period}): zero-padded")
        export_ok = pixel_export_allowed(info)
        if not export_ok:
            flags.append("BurnedInAnnotation=YES: possible PHI in pixels; pixel-derived outputs blocked")

        result = {
            "ef_percent": round(ef, 2),
            "ef_clip_sd": round(ef_sd, 2),
            "ef_category": ef_category(ef),
            "n_clips": len(preds),
            "clip_starts": starts,
            "clip_ef": [round(p, 2) for p in preds],
            "n_frames": n_frames,
            "frame_time_ms": info.get("frame_time_ms"),
            "normalization": {"mean": mean, "std": std, "source": norm_source},
            "source_pseudo_id": info.get("source_pseudo_id"),
            "identity": info.get("identity"),
            "phi_risk": not export_ok,
            "pixel_export_blocked": not export_ok,
            "flags": flags,
            "weights": weights_fingerprint(self.model_id, weights),
            "upstream": UPSTREAM,
            "license_note": LICENSE_NOTE,
            "license_notices": license_notices(self.model_id),  # informativo, no bloquea
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "ef.json"
        out_path.write_text(json.dumps(result, indent=2))
        return RunResult(output_path=out_path, metadata=result)
