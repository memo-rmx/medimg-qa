"""Brain tumor segmentation on multiparametric MRI (BraTS-style).

Two upstream PyTorch backends:

* ``backend="monai"`` (default): the MONAI Model Zoo bundle
  ``brats_mri_segmentation`` (SegResNet, Apache-2.0, trained on BraTS 2018).
  Pre/post-processing mirrors the bundle's ``configs/inference.json``:
  channel-wise non-zero z-score normalisation, sliding-window inference
  (ROI 240x240x160, overlap 0.5), sigmoid, threshold 0.5 and the
  TC/WT/ET -> {1, 2, 4} label mapping.
* ``backend="nnunet"``: ``nnUNetv2_predict`` on a model folder the user
  supplies (``nnunet_results`` + ``nnunet_dataset``). nnU-Net v2 publishes no
  pretrained BraTS checkpoint, so this backend is opt-in only. Labels follow
  nnU-Net's Dataset137_BraTS2021 conversion (1 edema, 2 necrosis/non-enhancing,
  3 enhancing).

Inputs: a study directory with co-registered, skull-stripped T1c, T1, T2 and
FLAIR NIfTI files (BraTS preprocessing: 1 mm isotropic, SRI-24 space).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .base import Adapter, RunResult
from .rm_common import find_sequences, run_command, voxel_volume_mm3

MONAI_BUNDLE = "brats_mri_segmentation"
MONAI_UPSTREAM = "https://github.com/Project-MONAI/model-zoo/tree/dev/models/brats_mri_segmentation"
NNUNET_UPSTREAM = "https://github.com/MIC-DKFZ/nnUNet"

SEQUENCE_PATTERNS = {
    "t1c": ["t1c", "t1ce", "t1gd", "t1post", "t1-ce"],
    "t1": ["t1", "t1n", "t1w", "t1native"],
    "t2": ["t2", "t2w"],
    "flair": ["flair", "t2f"],
}
#: channel order expected by the MONAI bundle (metadata.json channel_def)
MONAI_CHANNELS = ("t1c", "t1", "t2", "flair")
#: channel order of nnU-Net's Dataset137_BraTS2021 conversion script
NNUNET_CHANNELS = ("t1", "t1c", "t2", "flair")

#: output label conventions -> region membership
MONAI_LABELS = {"necrosis_non_enhancing": 1, "edema": 2, "enhancing": 4}
NNUNET_LABELS = {"edema": 1, "necrosis_non_enhancing": 2, "enhancing": 3}


def normalize_nonzero_channelwise(image: Any) -> Any:
    """MONAI ``NormalizeIntensity(nonzero=True, channel_wise=True)`` in numpy."""
    import numpy as np

    out = np.asarray(image, dtype=np.float32).copy()
    for c in range(out.shape[0]):
        chan = out[c]
        mask = chan != 0
        if not mask.any():
            continue
        vals = chan[mask]
        std = float(vals.std())
        chan[mask] = (vals - float(vals.mean())) / (std if std > 0 else 1.0)
    return out


def channels_to_brats_labels(probs: Any, threshold: float = 0.5) -> Any:
    """(TC, WT, ET) probabilities -> label map, as in the bundle's postprocessing.

    ``ET -> 4``, else ``TC -> 1``, else ``WT -> 2``, else 0.
    """
    import numpy as np

    probs = np.asarray(probs)
    tc, wt, et = (probs[i] > threshold for i in range(3))
    labels = np.zeros(probs.shape[1:], dtype=np.uint8)
    labels[wt] = 2
    labels[tc] = 1
    labels[et] = 4
    return labels


def tumor_volumes_cm3(label_map: Any, zooms: Any, labels: dict[str, int]) -> dict[str, float]:
    """Sub-region (ET, NCR/NET, ED) and BraTS composite (TC, WT) volumes in cm3."""
    import numpy as np

    label_map = np.asarray(label_map)
    vox = voxel_volume_mm3(zooms) / 1000.0
    counts = {name: int((label_map == value).sum()) for name, value in labels.items()}
    et = counts["enhancing"]
    ncr = counts["necrosis_non_enhancing"]
    ed = counts["edema"]
    return {
        "enhancing_tumor": round(et * vox, 3),
        "necrosis_non_enhancing": round(ncr * vox, 3),
        "edema": round(ed * vox, 3),
        "tumor_core": round((et + ncr) * vox, 3),
        "whole_tumor": round((et + ncr + ed) * vox, 3),
    }


def _monai_predict_fn(opts: dict[str, Any], workdir: Path) -> Callable[[Any], Any]:
    try:
        import torch
        from monai.bundle import download
        from monai.inferers import sliding_window_inference
        from monai.networks.nets import SegResNet
    except ImportError as exc:  # pragma: no cover - exercised via predict_fn in tests
        raise RuntimeError(
            "MONAI/PyTorch not installed: `pip install monai torch nibabel` "
            "(see models/catalog/rm.yaml:brats_mri_segmentation)."
        ) from exc

    bundle_dir = Path(opts.get("bundle_dir") or workdir / "bundles")
    ckpt = bundle_dir / MONAI_BUNDLE / "models" / "model.pt"
    if not ckpt.exists():
        # Downloads the bundle (code + weights) from MONAI's hosting on first use.
        download(name=MONAI_BUNDLE, bundle_dir=str(bundle_dir), **({"source": opts["bundle_source"]} if opts.get("bundle_source") else {}))
    device = torch.device(opts.get("device_str") or ("cuda" if torch.cuda.is_available() and opts.get("device", "gpu") != "cpu" else "cpu"))
    net = SegResNet(blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=16, in_channels=4, out_channels=3, dropout_prob=0.2)
    state = torch.load(str(ckpt), map_location=device)
    net.load_state_dict(state.get("model", state) if isinstance(state, dict) else state)
    net.to(device).eval()

    def predict(image: Any) -> Any:
        with torch.no_grad():
            x = torch.from_numpy(image[None]).float().to(device)
            logits = sliding_window_inference(x, roi_size=(240, 240, 160), sw_batch_size=1, predictor=net, overlap=0.5)
            return torch.sigmoid(logits)[0].cpu().numpy()

    return predict


class BrainTumorAdapter(Adapter):
    """BraTS-style glioma sub-region segmentation (MONAI SegResNet or nnU-Net v2)."""

    model_id = "brats_mri_segmentation"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        input_path = Path(input_path)
        output_dir = Path(output_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"input not found: {input_path}")
        output_dir.mkdir(parents=True, exist_ok=True)
        seqs = find_sequences(input_path, SEQUENCE_PATTERNS, opts.get("sequences"))
        backend = opts.get("backend", "monai")
        if backend == "monai":
            return self._run_monai(seqs, output_dir, opts)
        if backend == "nnunet":
            return self._run_nnunet(seqs, output_dir, opts)
        raise ValueError(f"unknown backend {backend!r} (use 'monai' or 'nnunet')")

    def _run_monai(self, seqs: dict[str, Path], output_dir: Path, opts: dict[str, Any]) -> RunResult:
        import nibabel as nib
        import numpy as np

        imgs = [nib.load(str(seqs[c])) for c in MONAI_CHANNELS]
        shapes = {img.shape[:3] for img in imgs}
        if len(shapes) != 1:
            raise ValueError(f"sequences must be co-registered on the same grid, got shapes {sorted(shapes)}")
        image = np.stack([np.asarray(img.get_fdata(), dtype=np.float32) for img in imgs])
        image = normalize_nonzero_channelwise(image)

        predict = opts.get("predict_fn") or _monai_predict_fn(opts, output_dir)
        probs = np.asarray(predict(image))
        if probs.shape != (3, *image.shape[1:]):
            raise ValueError(f"expected (3, *spatial) probabilities, got {probs.shape}")
        labels = channels_to_brats_labels(probs, float(opts.get("threshold", 0.5)))

        ref = imgs[0]
        seg_path = output_dir / "brain_tumor_seg.nii.gz"
        nib.save(nib.Nifti1Image(labels, ref.affine, ref.header), str(seg_path))
        zooms = ref.header.get_zooms()[:3]
        metadata = {
            "backend": "monai",
            "bundle": MONAI_BUNDLE,
            "label_convention": MONAI_LABELS,
            "volumes_cm3": tumor_volumes_cm3(labels, zooms, MONAI_LABELS),
            "sequences": {k: str(v) for k, v in seqs.items()},
            "upstream": MONAI_UPSTREAM,
        }
        return RunResult(output_path=seg_path, metadata=metadata)

    def build_nnunet_command(self, in_dir: Path, out_dir: Path, opts: dict[str, Any]) -> list[str]:
        dataset = opts.get("nnunet_dataset")
        if not dataset:
            raise ValueError("nnunet backend needs nnunet_dataset (e.g. 'Dataset137_BraTS2021') and nnunet_results")
        cmd = [
            "nnUNetv2_predict", "-i", str(in_dir), "-o", str(out_dir),
            "-d", str(dataset), "-c", str(opts.get("nnunet_configuration", "3d_fullres")),
        ]
        folds = opts.get("nnunet_folds")
        if folds is not None:
            cmd += ["-f", *[str(f) for f in folds]]
        if opts.get("nnunet_trainer"):
            cmd += ["-tr", str(opts["nnunet_trainer"])]
        if opts.get("device", "gpu") == "cpu":
            cmd += ["-device", "cpu"]
        return cmd

    def _run_nnunet(self, seqs: dict[str, Path], output_dir: Path, opts: dict[str, Any]) -> RunResult:
        import shutil

        import nibabel as nib
        import numpy as np

        results = opts.get("nnunet_results")
        if not results:
            raise ValueError(
                "nnunet backend needs nnunet_results=<folder with trained BraTS model>; "
                "nnU-Net v2 ships no pretrained BraTS weights (see catalog entry 'nnunet')."
            )
        in_dir = output_dir / "nnunet_input"
        out_dir = output_dir / "nnunet_output"
        in_dir.mkdir(exist_ok=True)
        out_dir.mkdir(exist_ok=True)
        channels = tuple(opts.get("nnunet_channels") or NNUNET_CHANNELS)
        for i, name in enumerate(channels):
            shutil.copyfile(seqs[name], in_dir / f"case_{i:04d}.nii.gz")
        cmd = self.build_nnunet_command(in_dir, out_dir, opts)
        run_command(cmd, env={
            "nnUNet_results": str(results),
            "nnUNet_raw": str(output_dir / "nnUNet_raw"),
            "nnUNet_preprocessed": str(output_dir / "nnUNet_preprocessed"),
        })
        seg_path = out_dir / "case.nii.gz"
        if not seg_path.exists():
            raise RuntimeError(f"nnUNetv2_predict did not write {seg_path}")
        img = nib.load(str(seg_path))
        label_conv = dict(opts.get("nnunet_labels") or NNUNET_LABELS)
        labels = np.asarray(img.get_fdata()).astype(np.uint8)
        metadata = {
            "backend": "nnunet",
            "nnunet_dataset": opts.get("nnunet_dataset"),
            "label_convention": label_conv,
            "volumes_cm3": tumor_volumes_cm3(labels, img.header.get_zooms()[:3], label_conv),
            "sequences": {k: str(v) for k, v in seqs.items()},
            "upstream": NNUNET_UPSTREAM,
        }
        return RunResult(output_path=seg_path, metadata=metadata)
