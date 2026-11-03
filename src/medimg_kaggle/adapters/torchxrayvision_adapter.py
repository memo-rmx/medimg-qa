"""Real adapter for TorchXRayVision (github.com/mlmed/torchxrayvision).

Lazy-imports torchxrayvision/torch so the rest of this project works without
them installed (they are intentionally NOT a default dependency here).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import Adapter, RunResult


def _load_pixel_array(input_path: Path):
    import numpy as np

    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError("pydicom is not installed. Install with `pip install pydicom`.") from exc

    if input_path.is_dir():
        candidates = sorted(p for p in input_path.rglob("*") if p.is_file())
        if not candidates:
            raise FileNotFoundError(f"no files found under {input_path}")
        input_path = candidates[0]
    ds = pydicom.dcmread(str(input_path))
    return np.asarray(ds.pixel_array, dtype=np.float32)


class RxChestAdapter(Adapter):
    """Runs TorchXRayVision's DenseNet classifier on a frontal chest X-ray."""

    model_id = "torchxrayvision"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        try:
            import torch
            import torchxrayvision as xrv
        except ImportError as exc:  # pragma: no cover - exercised via mocks in tests
            raise RuntimeError(
                "torchxrayvision is not installed. Install the upstream package with "
                "`pip install torchxrayvision torch` (see models/catalog/rx.yaml:torchxrayvision)."
            ) from exc

        input_path = Path(input_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if not input_path.exists():
            raise FileNotFoundError(f"input not found: {input_path}")

        img = _load_pixel_array(input_path)
        # DICOM CR/DX is often 12-16 bit: normalize by the actual max, not 255.
        img = xrv.datasets.normalize(img, float(img.max()) or 255.0)
        if img.ndim == 3:
            img = img.mean(axis=2)
        img = img[None, ...]
        img = xrv.datasets.XRayCenterCrop()(img)
        img = xrv.datasets.XRayResizer(224)(img)  # models expect 224x224

        weights = opts.get("weights", "densenet121-res224-all")
        model = opts.get("model") or xrv.models.DenseNet(weights=weights)
        with torch.no_grad():
            tensor = torch.from_numpy(img).unsqueeze(0).float()
            outputs = model(tensor)
        probs = outputs[0].detach().cpu().numpy().tolist()
        pathologies = dict(zip(model.pathologies, probs))

        result_path = output_dir / "pathologies.json"
        result_path.write_text(json.dumps(pathologies, indent=2))

        metadata = {
            "weights": weights,
            "pathologies": pathologies,
            "upstream": "https://github.com/mlmed/torchxrayvision",
        }
        return RunResult(output_path=result_path, metadata=metadata)
