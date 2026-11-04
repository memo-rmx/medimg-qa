"""Adapter for TRFE+ thyroid nodule segmentation (github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation).

Reproduces upstream ``eval.py`` inference for ``-model_name trfeplus``:
RGB image resized to 224x224, ImageNet mean/std normalization,
``nodule_pred, gland_pred, _ = net(x)``, ``sigmoid`` and a 0.5 threshold,
mask resized back to the input size. The upstream architecture is imported
from a local clone of the repo (``repo_dir`` / ``MEDIMG_TRFE_REPO``), since
it is not a pip package.

From the nodule mask the adapter derives size and the ACR "taller-than-wide"
shape feature and passes them, together with any radiologist-supplied
lexicon features, to the rule-based ACR TI-RADS calculator
(``qa/tirads.py``). Composition, echogenicity, margin and echogenic foci are
NOT predicted by the model: when not supplied, the TI-RADS level is a lower
bound (``complete=False``).

Inputs are validated before inference: a DICOM input must be a single
study and patient (one StudyInstanceUID and PatientID) and a US thyroid acquisition (BodyPartExamined
or descriptions); header-less ``.npy``/``.avi`` inputs require the caller to
assert ``acquisition="thyroid"``. Weights are loaded with
``eco_common.safe_torch_load`` (``weights_only=True``; repairs re-zipped
checkpoints that fail with ``Expected hasRecord("version")``, unwraps a zipped
``.pth`` and accepts TorchScript via ``torch.jit.load``). If the source declares
``BurnedInAnnotation=YES`` the case is flagged and the mask is not exported.

LICENSE: code is MIT, but the trained checkpoints (and the TN3K dataset)
are distributed via Baidu Pan / Google Drive without an explicit license,
recorded as information only (``license_note`` / ``license_notices`` in the
output; licenses never block a run). The adapter never downloads weights.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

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

UPSTREAM = "https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation"
LICENSE_NOTE = "code MIT; trained checkpoints/TN3K data shared via Baidu Pan/Google Drive with no explicit license"

INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_image(rgb: Any) -> Any:
    """``(H, W, 3)`` 0-255 -> ``(1, 3, 224, 224)`` ImageNet-normalized float32."""
    import numpy as np

    img = resize_bilinear(np.asarray(rgb, dtype=np.float32), INPUT_SIZE, INPUT_SIZE)
    scale = 255.0 if img.max() > 1.0 else 1.0
    img = (img / scale - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return img.transpose(2, 0, 1)[None].astype(np.float32)


def largest_component(mask: Any) -> Any:
    """Keep the largest 4-connected foreground component of a 2D boolean mask."""
    import numpy as np

    mask = np.asarray(mask, dtype=bool)
    labels = np.zeros(mask.shape, dtype=np.int32)
    best_label, best_size, current = 0, 0, 0
    h, w = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if labels[y, x]:
            continue
        current += 1
        stack = [(y, x)]
        labels[y, x] = current
        size = 0
        while stack:
            cy, cx = stack.pop()
            size += 1
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = current
                    stack.append((ny, nx))
        if size > best_size:
            best_label, best_size = current, size
    return labels == best_label if best_label else np.zeros_like(mask)


def mask_features(mask: Any, gray: Any, spacing_mm: tuple[float, float] | None) -> dict[str, Any]:
    """Geometry (+ an echogenicity hint) of the nodule mask at input resolution."""
    import numpy as np

    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return {"nodule_found": False}
    height_px = int(ys.max() - ys.min() + 1)  # antero-posterior (image rows)
    width_px = int(xs.max() - xs.min() + 1)
    feats: dict[str, Any] = {
        "nodule_found": True,
        "area_px": int(mask.sum()),
        "bbox_px": [int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())],
        "height_px": height_px,
        "width_px": width_px,
    }
    if spacing_mm:
        height_mm = height_px * spacing_mm[0]
        width_mm = width_px * spacing_mm[1]
        feats.update(height_mm=round(height_mm, 2), width_mm=round(width_mm, 2),
                     max_diameter_cm=round(max(height_mm, width_mm) / 10.0, 3))
        feats["taller_than_wide"] = height_mm > width_mm
    else:
        feats["max_diameter_cm"] = None
        feats["taller_than_wide"] = height_px > width_px  # assumes square pixels
    # Echogenicity hint: nodule mean vs a surrounding band (proxy for parenchyma).
    y0, x0, y1, x1 = feats["bbox_px"]
    pad = max(3, int(0.25 * max(height_px, width_px)))
    ring = np.zeros_like(mask)
    ring[max(0, y0 - pad):y1 + pad + 1, max(0, x0 - pad):x1 + pad + 1] = True
    ring &= ~mask
    inside = float(gray[mask].mean())
    around = float(gray[ring].mean()) if ring.any() else float("nan")
    feats["echogenicity_ratio_hint"] = round(inside / around, 3) if around and around == around else None
    return feats


def load_trfeplus(repo_dir: Path, weights_path: Path, device: str = "cpu") -> Any:
    """Import ``model.trfeplus.TRFEPLUS`` from a local upstream clone and load weights."""
    repo_dir = Path(repo_dir)
    if not (repo_dir / "model" / "trfeplus.py").exists():
        raise RuntimeError(f"{repo_dir} is not a clone of {UPSTREAM} (model/trfeplus.py missing)")
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from model.trfeplus import TRFEPLUS  # type: ignore[import-not-found]

    net = TRFEPLUS(in_ch=3, out_ch=1)
    state = safe_torch_load(weights_path, device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    net.load_state_dict(state)
    net.to(device)
    net.eval()
    return net


class ThyroidTrfeAdapter(Adapter):
    """Segments the dominant thyroid nodule and derives TI-RADS size/shape inputs."""

    model_id = "thyroid_tirads_model"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        import numpy as np

        from ..qa import tirads

        input_path = Path(input_path)
        output_dir = Path(output_dir)
        if not input_path.exists():
            raise FileNotFoundError("input not found")

        model = opts.get("model")
        weights = resolve_opt(opts, "weights", "MEDIMG_TRFE_WEIGHTS")
        repo_dir = resolve_opt(opts, "repo_dir", "MEDIMG_TRFE_REPO")
        if model is None:
            if not weights or not repo_dir:
                raise RuntimeError(
                    "thyroid_tirads_model needs a local upstream clone and checkpoint: pass "
                    "repo_dir=<git clone of TRFE-Net> and weights=<trfe-plus_best.pth> (or set "
                    "MEDIMG_TRFE_REPO / MEDIMG_TRFE_WEIGHTS); nothing is downloaded."
                )
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - exercised via mocks in tests
            raise RuntimeError("torch is not installed: `pip install torch torchvision`.") from exc

        enforce, acq_flags = check_acquisition(input_path, "thyroid", opts)
        device = opts.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        frames, info = load_frames(input_path, acquisition=enforce)
        frame_idx = int(opts.get("frame_index", 0))
        rgb = frames[frame_idx]
        h, w = rgb.shape[:2]
        spacing = opts.get("pixel_spacing_mm") or info.get("pixel_spacing_mm")

        if model is None:
            model = load_trfeplus(Path(repo_dir), Path(weights), device)
        with torch.no_grad():
            out = model(torch.from_numpy(preprocess_image(rgb)).float().to(device))
            nodule_logits = out[0] if isinstance(out, (tuple, list)) else out
            logits = np.asarray(nodule_logits.detach().cpu().numpy(), dtype=np.float32).reshape(INPUT_SIZE, INPUT_SIZE)
        prob = 1.0 / (1.0 + np.exp(-logits))
        prob_full = resize_bilinear(prob, h, w)
        threshold = float(opts.get("threshold", 0.5))
        mask = largest_component(prob_full > threshold)
        gray = rgb.mean(axis=-1)
        feats = mask_features(mask, gray, tuple(spacing) if spacing else None)

        flags: list[str] = list(acq_flags) + identity_flags(info.get("identity"))
        lexicon = dict(opts.get("features") or {})
        if not feats["nodule_found"]:
            flags.append("no nodule segmented: check image/view")
            score = None
        else:
            if "shape" not in lexicon:
                lexicon["shape"] = "taller_than_wide" if feats["taller_than_wide"] else "wider_than_tall"
                flags.append("shape derived from mask; ACR requires measurement on a transverse image")
            if not spacing:
                flags.append("no pixel spacing/US region calibration: size and FNA thresholds not assessed")
            score = tirads.score(lexicon, feats.get("max_diameter_cm"))
            if not score["complete"]:
                flags.append(f"TI-RADS is a lower bound; not assessed: {', '.join(score['not_assessed'])}")

        output_dir.mkdir(parents=True, exist_ok=True)
        export_ok = pixel_export_allowed(info)
        mask_path = None
        if export_ok and opts.get("save_mask", True):
            mask_path = output_dir / "nodule_mask.npy"
            np.save(mask_path, mask.astype(np.uint8))
        elif not export_ok:
            flags.append("BurnedInAnnotation=YES: possible PHI in pixels; mask/pixel export blocked")
        result = {
            "nodule": feats,
            "tirads": score,
            "flags": flags,
            "mask_path": str(mask_path) if mask_path else None,
            "source_pseudo_id": info.get("source_pseudo_id"),
            "identity": info.get("identity"),
            "phi_risk": not export_ok,
            "pixel_export_blocked": not export_ok,
            "frame_index": frame_idx,
            "weights": weights_fingerprint(self.model_id, weights),
            "upstream": UPSTREAM,
            "license_note": LICENSE_NOTE,
            "license_notices": license_notices(self.model_id),  # informativo, no bloquea
        }
        out_path = output_dir / "thyroid_tirads.json"
        out_path.write_text(json.dumps(result, indent=2))
        return RunResult(output_path=out_path, metadata=result)
