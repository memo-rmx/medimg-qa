"""Adapter for EchoNet-Dynamic EF regression (github.com/echonet/dynamic).

Reproduces the upstream inference path of ``echonet.utils.video``: a
torchvision ``r2plus1d_18`` with a single-output ``fc`` head, fed clips of
``frames`` (32) frames sampled every ``period`` (2) frames from a 112x112
apical-4-chamber video normalized by per-channel mean/std, with the EF
estimate averaged over all clips (upstream's test-time "all clips" mode).

LICENSE: the upstream code is "all rights reserved" (no redistribution or
use without written permission) and the released checkpoint
``r2plus1d_18_32_2_pretrained.pt`` has no separate license; the training
data is under a non-commercial research DUA. The adapter therefore refuses
to run unless the caller explicitly opts in (see ``eco_common``), and it
never downloads weights: pass a local ``weights`` path (or set
``MEDIMG_ECHONET_WEIGHTS``).

torch/torchvision are imported lazily, so this module imports without them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import Adapter, RunResult
from .eco_common import load_frames, require_restricted_opt_in, resize_bilinear, resolve_opt

UPSTREAM = "https://github.com/echonet/dynamic"
WEIGHTS_URL = "https://github.com/douyang/EchoNetDynamic/releases/download/v1.0.0/r2plus1d_18_32_2_pretrained.pt"
LICENSE_NOTE = "upstream code all-rights-reserved; checkpoint without explicit license; data under non-commercial DUA"

INPUT_SIZE = 112
#: Upstream initializes fc.bias to the training-set mean EF (55.6%).
EF_BIAS_INIT = 55.6
#: Physiologically plausible LVEF range; values outside are flagged.
PLAUSIBLE_EF = (5.0, 90.0)


def ef_category(ef: float) -> str:
    """Heart-failure LVEF category (ESC/ACC-AHA style cut-offs)."""
    if ef <= 40.0:
        return "reduced (<=40%)"
    if ef < 50.0:
        return "mildly reduced (41-49%)"
    return "preserved (>=50%)"


def preprocess_video(frames: Any, mean: Any = None, std: Any = None) -> Any:
    """``(F, H, W, 3)`` -> normalized float32 ``(3, F, 112, 112)`` like upstream ``Echo``."""
    import numpy as np

    frames = np.asarray(frames, dtype=np.float32)
    if frames.max() <= 1.0:  # accept [0, 1] inputs; upstream works on 0-255 values
        frames = frames * 255.0
    resized = np.stack([resize_bilinear(f, INPUT_SIZE, INPUT_SIZE) for f in frames])  # F,H,W,C
    video = resized.transpose(3, 0, 1, 2)  # C,F,H,W
    if mean is None or std is None:
        flat = video.reshape(3, -1)
        mean = flat.mean(axis=1)
        std = flat.std(axis=1)
    mean = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1, 1)
    std = np.where(std == 0, 1.0, std)
    return ((video - mean) / std).astype(np.float32)


def make_clips(video: Any, frames: int = 32, period: int = 2, clip_stride: int = 1, max_clips: int | None = None) -> Any:
    """All (strided) clips ``(N, 3, frames, H, W)``; zero-pads short videos like upstream."""
    import numpy as np

    c, f, h, w = video.shape
    needed = frames * period
    if f < needed:
        video = np.concatenate([video, np.zeros((c, needed - f, h, w), video.dtype)], axis=1)
        f = needed
    starts = np.arange(0, f - (frames - 1) * period, max(1, clip_stride))
    if max_clips is not None and len(starts) > max_clips:
        starts = starts[np.linspace(0, len(starts) - 1, max_clips).round().astype(int)]
    offsets = period * np.arange(frames)
    return np.stack([video[:, s + offsets] for s in starts]), starts


def build_model(weights_path: Path, device: str = "cpu") -> Any:
    """Build upstream's r2plus1d_18 EF regressor and load a local checkpoint."""
    import torch
    import torchvision

    model = torchvision.models.video.r2plus1d_18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model.fc.bias.data[0] = EF_BIAS_INIT
    checkpoint = torch.load(str(weights_path), map_location=device)
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    # Upstream saves from nn.DataParallel, so keys carry a "module." prefix.
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


class EchoNetDynamicAdapter(Adapter):
    """Estimates LVEF (%) from an apical-4-chamber echo cine."""

    model_id = "echonet_dynamic"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        import numpy as np

        input_path = Path(input_path)
        output_dir = Path(output_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"input not found: {input_path}")

        model = opts.get("model")
        weights = resolve_opt(opts, "weights", "MEDIMG_ECHONET_WEIGHTS")
        if model is None:
            require_restricted_opt_in(self.model_id, LICENSE_NOTE, opts)
            if not weights:
                raise RuntimeError(
                    "echonet_dynamic needs a local checkpoint: pass weights=<path> or set "
                    f"MEDIMG_ECHONET_WEIGHTS (upstream release: {WEIGHTS_URL}); nothing is downloaded."
                )
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - exercised via mocks in tests
            raise RuntimeError("torch/torchvision are not installed: `pip install torch torchvision`.") from exc

        device = opts.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        frames_per_clip = int(opts.get("frames", 32))
        period = int(opts.get("period", 2))
        batch_size = int(opts.get("batch_size", 16))

        raw, info = load_frames(input_path)
        if raw.shape[0] < 2:
            raise ValueError(f"EF needs a cine loop; got {raw.shape[0]} frame(s) from {input_path}")
        video = preprocess_video(raw, opts.get("mean"), opts.get("std"))
        clips, starts = make_clips(video, frames_per_clip, period, int(opts.get("clip_stride", 1)), opts.get("max_clips"))

        if model is None:
            model = build_model(Path(weights), device)
        preds: list[float] = []
        with torch.no_grad():
            for i in range(0, len(clips), batch_size):
                batch = torch.from_numpy(np.ascontiguousarray(clips[i:i + batch_size])).float().to(device)
                out = model(batch)
                preds.extend(float(v) for v in np.asarray(out.detach().cpu().numpy()).reshape(-1))

        ef = float(np.mean(preds))
        ef_sd = float(np.std(preds))
        flags: list[str] = []
        if not PLAUSIBLE_EF[0] <= ef <= PLAUSIBLE_EF[1]:
            flags.append(f"EF {ef:.1f}% outside plausible range {PLAUSIBLE_EF}: check view/input")
        if ef_sd > 7.5:
            flags.append(f"high clip-to-clip variability (SD {ef_sd:.1f} points): low confidence")
        if raw.shape[0] < frames_per_clip * period:
            flags.append(f"short cine ({raw.shape[0]} frames < {frames_per_clip * period}): zero-padded")

        result = {
            "ef_percent": round(ef, 2),
            "ef_clip_sd": round(ef_sd, 2),
            "ef_category": ef_category(ef),
            "n_clips": len(preds),
            "clip_starts": [int(s) for s in starts],
            "clip_ef": [round(p, 2) for p in preds],
            "n_frames": int(raw.shape[0]),
            "frame_time_ms": info.get("frame_time_ms"),
            "flags": flags,
            "weights": str(weights) if weights else "injected-model",
            "upstream": UPSTREAM,
            "license_note": LICENSE_NOTE,
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "ef.json"
        out_path.write_text(json.dumps(result, indent=2))
        return RunResult(output_path=out_path, metadata=result)
