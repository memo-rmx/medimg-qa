"""Real adapter for NYU breast density classifier (github.com/nyukat/breast_density_classifier).

Upstream code and pretrained PyTorch weights live in the git repository
(BSD-2-Clause; not on PyPI). The adapter imports ``models_torch`` from a
local clone (``repo_dir`` / ``MEDIMG_NYU_DENSITY_REPO``) lazily, so the rest
of this project works without torch installed.

Upstream contract (density_model_torch.py): one exam = four views (L-CC,
R-CC, L-MLO, R-MLO), each 2600x2000, standardized per image; the ``cnn``
model takes a dict of [1,1,H,W] tensors, the ``histogram`` model takes
50-bin normalized histograms concatenated in VIEWS order. Output: softmax over
BI-RADS density a/b/c/d.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .base import Adapter, RunResult

GIT_URL = "https://github.com/nyukat/breast_density_classifier"
INPUT_SHAPE = (2600, 2000)
BIRADS = ("a", "b", "c", "d")
BIRADS_LABELS = {
    "a": "almost entirely fatty",
    "b": "scattered areas of fibroglandular density",
    "c": "heterogeneously dense",
    "d": "extremely dense",
}
_WEIGHTS = {
    "cnn": "saved_models/BreastDensity_BaselineBreastModel/model.p",
    "histogram": "saved_models/BreastDensity_BaselineHistogramModel/model.p",
}


def _import_upstream(repo_dir: Path):
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    import models_torch  # noqa: PLC0415 - provided by the upstream clone

    return models_torch


class MgDensityAdapter(Adapter):
    """Runs the NYU density model (``cnn`` default, or ``histogram``) on a 4-view MG study."""

    model_id = "mg_density_model"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        try:
            import numpy as np
            import torch
        except ImportError as exc:  # pragma: no cover - exercised via mocks in tests
            raise RuntimeError(
                "torch and numpy are required. Install with `pip install torch numpy` and clone "
                f"{GIT_URL} (see models/catalog/mg.yaml:mg_density_model)."
            ) from exc
        from ..qa import mg_common

        mg_common.check_model_license(self.model_id, **mg_common.license_opts(opts))
        input_path = Path(input_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        model_type = opts.get("model_type", "cnn")
        if model_type not in _WEIGHTS:
            raise ValueError(f"model_type must be one of {sorted(_WEIGHTS)}, got {model_type!r}")
        views = opts.get("study") or mg_common.load_study(input_path, **mg_common.study_opts(opts))
        missing = [v for v in mg_common.VIEWS if v not in views]
        if missing:
            raise mg_common.MgInputError(f"BI-RADS density needs all 4 standard views; missing {missing}")
        images = {v: mg_common.standardize(mg_common.resize(views[v].pixels, INPUT_SHAPE)) for v in mg_common.VIEWS}

        device = torch.device("cuda" if opts.get("device", "cpu") in {"gpu", "cuda"} else "cpu")
        model = opts.get("model")
        if model is None:
            repo_dir = mg_common.resolve_repo(opts, "MEDIMG_NYU_DENSITY_REPO", GIT_URL, "breast_density_classifier")
            upstream = _import_upstream(repo_dir)
            if model_type == "cnn":
                model = upstream.BaselineBreastModel(device, nodropout_probability=1.0, gaussian_noise_std=0.0)
            else:
                model = upstream.BaselineHistogramModel(num_bins=int(opts.get("bins_histogram", 50)))
            weights = Path(opts.get("weights_path") or repo_dir / _WEIGHTS[model_type])
            model.load_state_dict(mg_common.safe_torch_load(torch, weights, device))
            model = model.to(device)
        model.eval()

        if model_type == "cnn":
            x = {v: torch.Tensor(images[v][None, None, ...]).to(device) for v in mg_common.VIEWS}
        else:
            bins = int(opts.get("bins_histogram", 50))
            feats = []
            for v in mg_common.VIEWS:
                hist, _ = np.histogram(images[v], bins=bins)
                feats.append(hist / max(hist.sum(), 1))
            x = torch.Tensor(np.concatenate(feats)[None, :]).to(device)

        with torch.no_grad():
            probs = np.asarray(model(x).cpu().numpy(), dtype=float)[0].tolist()
        if len(probs) != 4:
            raise RuntimeError(f"expected 4 density probabilities, got {len(probs)}")
        probabilities = dict(zip(BIRADS, probs))
        category = max(probabilities, key=probabilities.get)

        result = {
            "birads_density": category,
            "birads_density_label": BIRADS_LABELS[category],
            "probabilities": probabilities,
            "dense_breast": category in {"c", "d"},
            "model_type": model_type,
            "images": {v: views[v].image_id for v in mg_common.VIEWS},
            **views.export_ids(),
            "upstream": GIT_URL,
        }
        result_path = output_dir / "mg_density.json"
        result_path.write_text(json.dumps(result, indent=2))
        return RunResult(output_path=result_path, metadata=result)
