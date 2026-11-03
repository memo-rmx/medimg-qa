"""Real adapter for GMIC (github.com/nyukat/GMIC), used by the mg_mass_calc module.

GMIC (Globally-Aware Multiple Instance Classifier, Shen et al. 2021) predicts,
per mammography view, the probability of a *benign* and a *malignant* finding
and produces class saliency maps (46x30) that localize the responsible
regions. It is weakly supervised: it does **not** separate masses from
calcifications, so regions are reported as ``suspicious_region`` with a
benign/malignant saliency channel. Code and weights (5 GMIC-ResNet-18
models, ``models/sample_model_{1..5}.p``) ship in the git repo under
GNU AGPL-3.0 (copyleft, also for network use).

Preprocessing is an approximation of upstream's: right views are flipped
(upstream ``horizontal_flip='NO'``), the breast is cropped by intensity
bounding box instead of upstream's "best center" window search, resized to
2944x1920 and standardized.
"""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path
from typing import Any

from .base import Adapter, RunResult

GIT_URL = "https://github.com/nyukat/GMIC"
INPUT_SHAPE = (2944, 1920)
CLASSES = ("benign", "malignant")
#: Upstream src/constants.py PERCENT_T_DICT (top-t% pooling per pretrained model).
PERCENT_T = {"1": 0.02, "2": 0.03, "3": 0.03, "4": 0.05, "5": 0.1}
#: Upstream run_model.py hyper-parameters.
GMIC_PARAMETERS = {
    "device_type": "cpu",
    "gpu_number": 0,
    "max_crop_noise": (100, 100),
    "max_crop_size_noise": 100,
    "cam_size": (46, 30),
    "K": 6,
    "crop_shape": (256, 256),
    "post_processing_dim": 256,
    "num_classes": 2,
    "use_v1_global": False,
}


def _components(mask) -> list[list[tuple[int, int]]]:
    """4-connected components of a small 2D boolean array."""
    h, w = mask.shape
    seen = [[False] * w for _ in range(h)]
    comps = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y][x]:
                continue
            comp, queue = [], deque([(y, x)])
            seen[y][x] = True
            while queue:
                cy, cx = queue.popleft()
                comp.append((cy, cx))
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny][nx]:
                        seen[ny][nx] = True
                        queue.append((ny, nx))
            comps.append(comp)
    return comps


def saliency_regions(saliency, crop_box, image_shape, flipped: bool, threshold: float = 0.5) -> list[dict[str, Any]]:
    """Turn a [2, h, w] saliency array into regions with bboxes in original pixel coordinates.

    ``crop_box`` is (y0, x0, y1, x1) of the breast crop in the (possibly
    flipped) image; ``image_shape`` is the original (H, W).
    """
    import numpy as np

    saliency = np.asarray(saliency, dtype=np.float32)
    _, sh, sw = saliency.shape
    y0, x0, y1, x1 = crop_box
    sy, sx = (y1 - y0) / sh, (x1 - x0) / sw
    _, width = image_shape
    regions = []
    for ci, cls in enumerate(CLASSES):
        smap = saliency[ci]
        for comp in _components(smap >= threshold):
            ys = [p[0] for p in comp]
            xs = [p[1] for p in comp]
            by0, by1 = y0 + min(ys) * sy, y0 + (max(ys) + 1) * sy
            bx0, bx1 = x0 + min(xs) * sx, x0 + (max(xs) + 1) * sx
            if flipped:  # map back to the original (unflipped) orientation
                bx0, bx1 = width - bx1, width - bx0
            regions.append({
                "type": "suspicious_region",
                "saliency_class": cls,
                "score": round(float(max(smap[p] for p in comp)), 4),
                "bbox": [int(round(by0)), int(round(bx0)), int(round(by1)), int(round(bx1))],
                "bbox_format": "y0,x0,y1,x1 (pixels, original image)",
                "area_fraction": round(len(comp) / float(sh * sw), 4),
            })
    return sorted(regions, key=lambda r: -r["score"])


def _import_gmic(repo_dir: Path):
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from src.modeling import gmic  # noqa: PLC0415 - provided by the upstream clone

    return gmic


class MgMassCalcAdapter(Adapter):
    """Runs GMIC per view on an MG study and extracts saliency-based suspicious regions."""

    model_id = "mg_mass_calc_model"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        try:
            import numpy as np
            import torch
        except ImportError as exc:  # pragma: no cover - exercised via mocks in tests
            raise RuntimeError(
                "torch and numpy are required. Install with `pip install torch torchvision numpy` and "
                f"clone {GIT_URL} (see models/catalog/mg.yaml:mg_mass_calc_model)."
            ) from exc
        from ..qa import mg_common

        mg_common.check_model_license(self.model_id, bool(opts.get("allow_restricted", False)))
        input_path = Path(input_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        views = opts.get("views") or mg_common.load_study(input_path, required=())
        if not views:
            raise mg_common.MgInputError(f"no MG views with laterality/view position found in {input_path}")
        model_index = str(opts.get("model_index", "1"))
        if model_index not in PERCENT_T:
            raise ValueError(f"model_index must be one of {sorted(PERCENT_T)}")
        threshold = float(opts.get("saliency_threshold", 0.5))
        device = torch.device("cuda" if opts.get("device", "cpu") in {"gpu", "cuda"} else "cpu")

        model = opts.get("model")
        if model is None:
            repo_dir = mg_common.resolve_repo(opts, "MEDIMG_GMIC_REPO", GIT_URL, "GMIC")
            gmic = _import_gmic(repo_dir)
            params = {**GMIC_PARAMETERS, "percent_t": PERCENT_T[model_index],
                      "device_type": "gpu" if device.type == "cuda" else "cpu"}
            model = gmic.GMIC(params)
            weights = Path(opts.get("weights_path") or repo_dir / "models" / f"sample_model_{model_index}.p")
            try:
                state = torch.load(str(weights), map_location=device, weights_only=True)
            except TypeError:  # very old torch without weights_only
                state = torch.load(str(weights), map_location=device)
            model.load_state_dict(state, strict=False)
            model = model.to(device)
        model.eval()

        per_view: dict[str, Any] = {}
        findings: list[dict[str, Any]] = []
        with torch.no_grad():
            for view in mg_common.VIEWS:
                if view not in views:
                    continue
                img = np.asarray(views[view].pixels, dtype=np.float32)
                flipped = view.startswith("R")
                work = np.fliplr(img) if flipped else img
                box = mg_common.breast_bbox(work)
                crop = work[box[0]:box[2], box[1]:box[3]]
                x = mg_common.standardize(mg_common.resize(crop, INPUT_SHAPE))
                out = model(torch.Tensor(np.ascontiguousarray(x)[None, None, ...]).to(device))
                benign, malignant = (float(v) for v in np.asarray(out.cpu().numpy())[0][:2])
                saliency = np.asarray(model.saliency_map.cpu().numpy())[0]
                regions = saliency_regions(saliency, box, img.shape, flipped, threshold)
                for r in regions:
                    r.update({"view": view, "side": view[0]})
                findings.extend(regions)
                per_view[view] = {
                    "benign_prob": round(benign, 4),
                    "malignant_prob": round(malignant, 4),
                    "image_shape": list(img.shape),
                    "n_regions": len(regions),
                    "source": views[view].source,
                }

        result = {
            "per_view": per_view,
            "findings": findings,
            "max_malignant_prob": max(v["malignant_prob"] for v in per_view.values()),
            "model_index": model_index,
            "saliency_threshold": threshold,
            "finding_types_note": "GMIC does not distinguish masses from calcifications; "
                                  "regions are weakly supervised saliency, not lesion segmentations.",
            "upstream": GIT_URL,
        }
        result_path = output_dir / "mg_findings.json"
        result_path.write_text(json.dumps(result, indent=2))
        return RunResult(output_path=result_path, metadata=result)
