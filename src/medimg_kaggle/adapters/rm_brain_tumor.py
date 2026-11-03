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

Inputs: a study directory with T1c, T1, T2 and FLAIR images directly inside
it. Both backends feed the four channels voxel-wise, so the sequences MUST
already be BraTS-preprocessed: co-registered on one grid (same shape,
spacing, orientation and origin), 1 mm isotropic and skull-stripped. This is
verified before inference (``check_spatial_match`` +
``check_brats_preprocessing``); a mismatch raises instead of producing a
silently wrong segmentation. Only NIfTI is read; .mha/.mhd/.nrrd/.mgz are
converted (SimpleITK/nibabel) in a temporary directory.

The nnU-Net prediction keeps its own affine: shape AND affine are checked
against the T1c reference (``check_prediction_geometry``) and a mismatch is
rejected; the reference affine is never stamped onto the prediction.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

from .base import Adapter, RunResult
from .rm_common import (
    SpatialMismatchError,
    check_same_study,
    check_spatial_match,
    find_sequences,
    image_suffix,
    prepare_image,
    read_geometry,
    require_study_uid,
    run_command,
    voxel_volume_mm3,
)

MONAI_BUNDLE = "brats_mri_segmentation"
MONAI_UPSTREAM = "https://github.com/Project-MONAI/model-zoo/tree/dev/models/brats_mri_segmentation"
NNUNET_UPSTREAM = "https://github.com/MIC-DKFZ/nnUNet"
#: formats read natively (nibabel); others are converted to NIfTI first.
BRATS_FORMATS = (".nii.gz", ".nii")
OUTPUT_NAME = "brain_tumor_seg.nii.gz"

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

#: BraTS preprocessing: 1 mm isotropic resampling + skull stripping.
BRATS_SPACING_MM = 1.0
BRATS_SPACING_TOL_MM = 0.05
#: Minimum fraction of exactly-zero voxels expected after skull stripping
#: (BraTS 240x240x155 volumes are ~80-90 % background). Heuristic, configurable.
MIN_BACKGROUND_FRACTION = 0.3


class PreprocessingError(ValueError):
    """Inputs do not meet the BraTS preprocessing assumptions of the model."""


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


def check_brats_preprocessing(
    zooms: Any,
    channels: dict[str, Any],
    min_background_fraction: float = MIN_BACKGROUND_FRACTION,
) -> list[str]:
    """Return the list of violated BraTS preprocessing assumptions (empty = OK)."""
    import numpy as np

    problems = []
    zooms = [float(z) for z in list(zooms)[:3]]
    if any(abs(z - BRATS_SPACING_MM) > BRATS_SPACING_TOL_MM for z in zooms):
        problems.append(f"spacing {[round(z, 3) for z in zooms]} mm is not 1 mm isotropic (BraTS resampling)")
    for name, data in channels.items():
        data = np.asarray(data)
        if not np.isfinite(data).all():
            problems.append(f"{name}: contains NaN/inf voxels")
            continue
        background = float((data == 0).mean())
        if background < min_background_fraction:
            problems.append(
                f"{name}: only {background:.0%} zero background (< {min_background_fraction:.0%}); "
                "looks not skull-stripped"
            )
    return problems


def _default_bundle_dir() -> Path:
    env = os.environ.get("MEDIMG_MONAI_BUNDLE_DIR")
    return Path(env) if env else Path.home() / ".cache" / "medimg_kaggle" / "monai_bundles"


def _monai_predict_fn(opts: dict[str, Any]) -> Callable[[Any], Any]:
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

    # Weights are cached outside the case output directory (never in results).
    bundle_dir = Path(opts.get("bundle_dir") or _default_bundle_dir())
    ckpt = bundle_dir / MONAI_BUNDLE / "models" / "model.pt"
    if not ckpt.exists():  # pragma: no cover - network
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


def check_prediction_geometry(
    pred_shape: tuple[int, ...],
    pred_affine: Any,
    ref_shape: tuple[int, ...],
    ref_affine: Any,
    atol_mm: float = 0.5,
) -> None:
    """Reject a prediction that is not on the reference (T1c) voxel grid.

    Compares shape and the full 4x4 affine (spacing, orientation and origin,
    tolerance ``atol_mm``) via ``check_spatial_match``. There is no
    nearest-neighbour resampling here: a mismatch raises SpatialMismatchError
    whose message carries no file paths.
    """
    import numpy as np

    if tuple(pred_shape) != tuple(ref_shape):
        raise SpatialMismatchError(f"prediction shape {tuple(pred_shape)} != input grid {tuple(ref_shape)}")
    pred_affine = np.asarray(pred_affine, dtype=float)
    ref_affine = np.asarray(ref_affine, dtype=float)
    if pred_affine.shape != (4, 4) or not np.all(np.isfinite(pred_affine)):
        raise SpatialMismatchError("prediction has no valid 4x4 affine")
    try:
        check_spatial_match(
            {"input": (ref_affine, tuple(ref_shape)), "prediction": (pred_affine, tuple(pred_shape))},
            atol_mm=atol_mm,
        )
    except SpatialMismatchError as exc:
        raise SpatialMismatchError(f"prediction affine does not match the input grid: {exc}") from exc
    if not np.allclose(pred_affine, ref_affine, atol=max(atol_mm, 1e-3)):
        raise SpatialMismatchError("prediction affine does not match the input grid")


class BrainTumorAdapter(Adapter):
    """BraTS-style glioma sub-region segmentation (MONAI SegResNet or nnU-Net v2)."""

    model_id = "brats_mri_segmentation"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        """Writes only ``brain_tumor_seg.nii.gz`` to ``output_dir``.

        Options: ``backend`` (monai|nnunet), ``allow_non_brats`` (report BraTS
        preprocessing violations as warnings instead of raising; spatial
        mismatch always raises), ``min_background_fraction``,
        ``require_study_uid``, ``sequences`` (explicit paths).
        """
        import nibabel as nib
        import numpy as np

        input_path = Path(input_path)
        output_dir = Path(output_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"input not found: {input_path.name}")
        backend = opts.get("backend", "monai")
        if backend not in ("monai", "nnunet"):
            raise ValueError(f"unknown backend {backend!r} (use 'monai' or 'nnunet')")
        if backend == "nnunet" and not (opts.get("nnunet_results") and opts.get("nnunet_dataset")):
            raise ValueError(
                "nnunet backend needs nnunet_results=<folder with a trained BraTS model> and "
                "nnunet_dataset (e.g. 'Dataset137_BraTS2021'); nnU-Net v2 ships no pretrained "
                "BraTS weights (see catalog entry 'nnunet')."
            )
        sources = find_sequences(input_path, SEQUENCE_PATTERNS, opts.get("sequences"))
        study = check_same_study(sources, require=require_study_uid(opts))
        output_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="rm_brain_tumor_") as tmp:
            tmp_dir = Path(tmp)
            seqs = {k: prepare_image(p, BRATS_FORMATS, tmp_dir / "converted", k) for k, p in sources.items()}
            geoms = {k: read_geometry(seqs[k]) for k in MONAI_CHANNELS}
            check_spatial_match(geoms, atol_mm=float(opts.get("spatial_atol_mm", 0.5)))

            imgs = {k: nib.load(str(seqs[k])) for k in MONAI_CHANNELS}
            data = {k: np.asarray(img.get_fdata(), dtype=np.float32) for k, img in imgs.items()}
            if any(d.ndim != 3 for d in data.values()):
                raise SpatialMismatchError("each sequence must be a single 3D volume")
            ref = imgs["t1c"]
            zooms = ref.header.get_zooms()[:3]
            problems = check_brats_preprocessing(
                zooms, data, float(opts.get("min_background_fraction", MIN_BACKGROUND_FRACTION))
            )
            if problems and not opts.get("allow_non_brats"):
                raise PreprocessingError(
                    "inputs do not meet BraTS preprocessing (co-registered, 1 mm isotropic, "
                    "skull-stripped): " + "; ".join(problems)
                    + ". Preprocess them (e.g. BraTS toolkit / CaPTk) or pass allow_non_brats=True."
                )

            if backend == "monai":
                # MONAI predicts on the input array itself: its grid IS the reference grid.
                labels, label_conv, extra = self._predict_monai(data, opts)
                pred_affine, pred_header = np.asarray(ref.affine, dtype=float), ref.header
            else:
                labels, label_conv, extra, pred_affine = self._predict_nnunet(seqs, tmp_dir, opts)
                pred_header = None
            check_prediction_geometry(
                np.asarray(labels).shape, pred_affine, data["t1c"].shape, ref.affine,
                atol_mm=float(opts.get("spatial_atol_mm", 0.5)),
            )

        seg_path = output_dir / OUTPUT_NAME
        # Keep the prediction's own affine (validated above); never stamp the reference's onto it.
        nib.save(nib.Nifti1Image(np.asarray(labels, dtype=np.uint8), pred_affine, pred_header), str(seg_path))
        metadata = {
            "backend": backend,
            **extra,
            "label_convention": label_conv,
            "volumes_cm3": tumor_volumes_cm3(labels, zooms, label_conv),
            "sequences_used": list(MONAI_CHANNELS),
            "input_formats": sorted({image_suffix(p) for p in sources.values()}),
            "converted_to_nifti": sorted(k for k, p in sources.items() if image_suffix(p) not in BRATS_FORMATS),
            "study_uid_check": study["status"],
            "study_uid_warning": study.get("warning"),
            "spatial_check": "passed",
            "preprocessing_warnings": problems,
            "outputs": {"segmentation": OUTPUT_NAME},
            "upstream": MONAI_UPSTREAM if backend == "monai" else NNUNET_UPSTREAM,
        }
        return RunResult(output_path=seg_path, metadata=metadata)

    def _predict_monai(self, data: dict[str, Any], opts: dict[str, Any]) -> tuple[Any, dict[str, int], dict[str, Any]]:
        import numpy as np

        image = normalize_nonzero_channelwise(np.stack([data[c] for c in MONAI_CHANNELS]))
        predict = opts.get("predict_fn") or _monai_predict_fn(opts)
        probs = np.asarray(predict(image))
        if probs.shape != (3, *image.shape[1:]):
            raise ValueError(f"expected (3, *spatial) probabilities, got {probs.shape}")
        labels = channels_to_brats_labels(probs, float(opts.get("threshold", 0.5)))
        return labels, MONAI_LABELS, {"bundle": MONAI_BUNDLE}

    def build_nnunet_command(self, in_dir: Path, out_dir: Path, opts: dict[str, Any]) -> list[str]:
        cmd = [
            "nnUNetv2_predict", "-i", str(in_dir), "-o", str(out_dir),
            "-d", str(opts["nnunet_dataset"]), "-c", str(opts.get("nnunet_configuration", "3d_fullres")),
        ]
        folds = opts.get("nnunet_folds")
        if folds is not None:
            cmd += ["-f", *[str(f) for f in folds]]
        if opts.get("nnunet_trainer"):
            cmd += ["-tr", str(opts["nnunet_trainer"])]
        if opts.get("device", "gpu") == "cpu":
            cmd += ["-device", "cpu"]
        return cmd

    def _predict_nnunet(self, seqs: dict[str, Path], tmp_dir: Path, opts: dict[str, Any]) -> tuple[Any, dict[str, int], dict[str, Any], Any]:
        import nibabel as nib
        import numpy as np

        in_dir, out_dir = tmp_dir / "nnunet_input", tmp_dir / "nnunet_output"
        in_dir.mkdir()
        out_dir.mkdir()
        channels = tuple(opts.get("nnunet_channels") or NNUNET_CHANNELS)
        for i, name in enumerate(channels):
            dst = in_dir / f"case_{i:04d}.nii.gz"
            if image_suffix(seqs[name]) == ".nii.gz":
                shutil.copyfile(seqs[name], dst)
            else:  # .nii -> re-encode as .nii.gz (a plain copy would be mislabelled)
                nib.save(nib.load(str(seqs[name])), str(dst))
        run_command(self.build_nnunet_command(in_dir, out_dir, opts), env={
            "nnUNet_results": str(opts["nnunet_results"]),
            "nnUNet_raw": str(tmp_dir / "nnUNet_raw"),
            "nnUNet_preprocessed": str(tmp_dir / "nnUNet_preprocessed"),
        })
        pred = out_dir / "case.nii.gz"
        if not pred.exists():
            raise RuntimeError("nnUNetv2_predict did not write its segmentation")
        pred_img = nib.load(str(pred))
        labels = np.asarray(pred_img.get_fdata()).round().astype(np.uint8)
        label_conv = dict(opts.get("nnunet_labels") or NNUNET_LABELS)
        return labels, label_conv, {"nnunet_dataset": str(opts["nnunet_dataset"])}, np.asarray(pred_img.affine, dtype=float)
