"""Real adapter for the MONAI Model Zoo ``lung_nodule_ct_detection`` bundle.

Upstream: https://github.com/Project-MONAI/model-zoo/tree/dev/models/lung_nodule_ct_detection
(RetinaNet 3D, trained on LUNA16; code + weights Apache-2.0 per the bundle
LICENSE/README; weights hosted on Hugging Face via ``monai.bundle download``).

The bundle is driven through ``python -m monai.bundle`` subprocesses so this
package never imports torch/MONAI itself. The bundle writes a JSON list of
``{"box": [[cx, cy, cz, w, h, d], ...], "label": [...], "label_scores": [...],
"image": ...}`` with boxes in world RAS mm (``cccwhd``).

Bundle settings used: ``whether_raw_luna16=True`` so that the bundle reads the
image with ITK (``affine_lps_to_ras``) and resamples it to its training
spacing (0.703125 x 0.703125 x 1.25 mm) itself; this is valid for any image
ITK can read, including NIfTI.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from .base import Adapter, RunResult

BUNDLE_NAME = "lung_nodule_ct_detection"
UPSTREAM = "https://github.com/Project-MONAI/model-zoo/tree/dev/models/lung_nodule_ct_detection"


class MonaiLungNoduleAdapter(Adapter):
    model_id = "lung-nodule"

    def __init__(self, runner: Callable[..., Any] | None = None):
        # Injected for tests; defaults to subprocess.run(check=True).
        self._runner = runner or (lambda cmd, **kw: subprocess.run(cmd, check=True, **kw))

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        input_path = Path(input_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if not input_path.exists():
            raise FileNotFoundError("CT input not found")

        bundle_parent = Path(opts.get("bundle_dir") or output_dir / "bundles")
        bundle_root = bundle_parent / BUNDLE_NAME
        py = opts.get("python", sys.executable)
        if not (bundle_root / "configs" / "inference.json").exists():
            # Downloads code + weights at RUNTIME only (never in tests).
            self._runner([py, "-m", "monai.bundle", "download", BUNDLE_NAME, "--bundle_dir", str(bundle_parent)])

        datalist = output_dir / "datalist.json"
        datalist.write_text(json.dumps({"validation": [{"image": str(input_path.resolve())}]}))
        result_name = "detections.json"
        device = opts.get("device", "gpu")
        cmd = [
            py, "-m", "monai.bundle", "run",
            "--config_file", str(bundle_root / "configs" / "inference.json"),
            "--bundle_root", str(bundle_root),
            "--whether_raw_luna16", "True",
            "--dataset_dir", "/",
            "--data_list_file_path", str(datalist),
            "--output_dir", str(output_dir),
            "--output_filename", result_name,
        ]  # fmt: skip
        if device == "cpu":
            cmd += ["--device", "$torch.device('cpu')", "--amp", "False"]
        self._runner(cmd, cwd=str(bundle_root))

        out = output_dir / result_name
        if not out.exists():
            raise RuntimeError("MONAI bundle did not write its detections output")
        return RunResult(
            output_path=out,
            metadata={"bundle": BUNDLE_NAME, "device": device, "box_mode": "cccwhd_world_ras_mm", "upstream": UPSTREAM},
        )
