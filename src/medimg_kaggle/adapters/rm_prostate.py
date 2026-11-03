"""PI-CAI baseline: csPCa detection on biparametric prostate MRI (T2W, ADC, HBV).

Mirrors the upstream Grand Challenge inference script
(github.com/DIAGNijmegen/picai_nnunet_semi_supervised_gc_algorithm, process.py):

1. ``picai_prep.preprocessing.Sample`` resamples/aligns the three scans and
   writes ``scan_0000..0002.nii.gz`` (nnU-Net v1 raw format).
2. ``nnUNet_predict -t Task2203_picai_baseline -m 3d_fullres
   -tr nnUNetTrainerV2_Loss_FL_and_CE_checkpoints -f 0 1 2 3 4 -chk model_best
   --save_npz`` with ``RESULTS_FOLDER`` pointing to the released ``results/``.
3. Softmax[1] is mapped back to the T2W grid and
   ``report_guided_annotation.extract_lesion_candidates(threshold="dynamic")``
   produces the detection map; case likelihood = max of the map.

LICENSE: code is Apache-2.0, but the weights were trained on the PI-CAI
public data/labels (CC BY-NC 4.0) and the algorithm card says "research use
only". This adapter therefore refuses to run unless the caller opts in
explicitly with ``accept_noncommercial=True`` or
``MEDIMG_ACCEPT_NONCOMMERCIAL=1``. Weights are never downloaded here.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Callable

from .base import Adapter, RunResult
from .rm_common import (
    SITK_SUFFIXES,
    check_same_study,
    check_spatial_match,
    find_sequences,
    image_suffix,
    noncommercial_opt_in,
    prepare_image,
    read_geometry,
    require_study_uid,
    run_command,
    voxel_volume_mm3,
)

UPSTREAM = "https://github.com/DIAGNijmegen/picai_nnunet_semi_supervised_gc_algorithm"
TASK = "Task2203_picai_baseline"
TRAINER = "nnUNetTrainerV2_Loss_FL_and_CE_checkpoints"
#: formats read natively by SimpleITK/picai_prep; .mgz is converted first.
PICAI_FORMATS = SITK_SUFFIXES
#: picai_prep resamples ADC/HBV onto the T2W grid, so grids may differ, but
#: upstream assumes the scans are "reasonably well aligned": the physical
#: centres of the three volumes must lie within this distance (configurable).
MAX_CENTER_OFFSET_MM = 30.0

SEQUENCE_PATTERNS = {
    "t2w": ["t2w", "t2", "tra", "t2tra"],
    "adc": ["adc"],
    "hbv": ["hbv", "dwi", "b1400", "b1500", "b2000", "highb"],
}


def summarize_detection_map(detection_map: Any, zooms: Any) -> list[dict[str, Any]]:
    """Lesion table from a PI-CAI detection map.

    In the upstream format every lesion candidate is a connected blob filled
    with a single likelihood value, so each distinct non-zero value plus its
    connected component is one lesion.
    """
    import numpy as np

    from .rm_common import connected_components

    dmap = np.asarray(detection_map, dtype=np.float32)
    vox_cm3 = voxel_volume_mm3(zooms) / 1000.0
    labels, n = connected_components(dmap > 0)
    lesions = []
    for idx in range(1, n + 1):
        comp = labels == idx
        lesions.append({
            "lesion_id": idx,
            "likelihood": round(float(dmap[comp].max()), 4),
            "volume_cm3": round(float(comp.sum()) * vox_cm3, 3),
            "centroid_voxel": [round(float(c), 1) for c in np.argwhere(comp).mean(axis=0)],
        })
    lesions.sort(key=lambda d: d["likelihood"], reverse=True)
    return lesions


def _fallback_lesion_candidates(softmax: Any, threshold: float) -> Any:
    """Simplified candidate extraction used only when report_guided_annotation is absent."""
    import numpy as np

    from .rm_common import connected_components

    softmax = np.asarray(softmax, dtype=np.float32)
    labels, n = connected_components(softmax >= threshold)
    out = np.zeros_like(softmax)
    for idx in range(1, n + 1):
        comp = labels == idx
        out[comp] = softmax[comp].max()
    return out


def extract_candidates(softmax: Any, threshold: Any = "dynamic") -> tuple[Any, str]:
    try:
        from report_guided_annotation import extract_lesion_candidates
    except ImportError:
        fixed = 0.5 if threshold == "dynamic" else float(threshold)
        return _fallback_lesion_candidates(softmax, fixed), f"fallback_fixed_threshold_{fixed}"
    return extract_lesion_candidates(softmax, threshold=threshold)[0], f"report_guided_annotation_{threshold}"


class PicaiBaselineAdapter(Adapter):
    """Runs the PI-CAI semi-supervised nnU-Net baseline (non-commercial weights)."""

    model_id = "picai_baseline"

    def build_command(self, in_dir: Path, out_dir: Path, opts: dict[str, Any]) -> list[str]:
        cmd = [
            "nnUNet_predict", "-t", str(opts.get("task", TASK)),
            "-i", str(in_dir), "-o", str(out_dir),
            "-m", "3d_fullres", "-tr", str(opts.get("trainer", TRAINER)),
            "--num_threads_preprocessing", "2", "--num_threads_nifti_save", "1",
            "-f", *[str(f) for f in opts.get("folds", (0, 1, 2, 3, 4))],
            "-chk", str(opts.get("checkpoint", "model_best")),
            "--save_npz",
        ]
        if opts.get("disable_tta"):
            cmd.append("--disable_tta")
        return cmd

    def _upstream_predict(self, seqs: dict[str, Path], workdir: Path, opts: dict[str, Any]) -> tuple[Any, Any]:
        """Return (softmax on T2W grid as numpy ZYX, reference SimpleITK image)."""
        try:
            import numpy as np
            import SimpleITK as sitk
            from picai_baseline.nnunet.softmax_export import (
                save_softmax_nifti_from_softmax,
            )
            from picai_prep.data_utils import atomic_image_write
            from picai_prep.preprocessing import Sample
        except ImportError as exc:  # pragma: no cover - exercised via predict_fn in tests
            raise RuntimeError(
                "PI-CAI dependencies missing: `pip install picai_prep picai_baseline "
                "report_guided_annotation SimpleITK nnunet` (nnU-Net v1)."
            ) from exc
        import pickle

        results = opts.get("nnunet_results")
        if not results:
            raise ValueError(
                "picai_baseline needs nnunet_results=<the released results/ folder> "
                f"(see {UPSTREAM}); weights are not downloaded automatically."
            )
        in_dir, out_dir = workdir / "nnunet_input", workdir / "nnunet_output"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        scans = [sitk.ReadImage(str(seqs[k])) for k in ("t2w", "adc", "hbv")]
        sample = Sample(scans=scans)
        sample.preprocess()
        for i, scan in enumerate(sample.scans):
            atomic_image_write(scan, in_dir / f"scan_{i:04d}.nii.gz")

        run_command(self.build_command(in_dir, out_dir, opts), env={"RESULTS_FOLDER": str(results)})
        pred = np.array(np.load(str(out_dir / "scan.npz"))["softmax"][1]).astype("float32")
        with open(out_dir / "scan.pkl", "rb") as fh:
            properties = pickle.load(fh)
        dst = out_dir / "softmax.nii.gz"
        save_softmax_nifti_from_softmax(
            segmentation_softmax=np.stack([1 - pred, pred]),
            out_fname=str(dst),
            properties_dict=properties,
        )
        softmax = sitk.GetArrayFromImage(sitk.ReadImage(str(dst)))
        return softmax, scans[0]

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        """Writes only the detection map to ``output_dir`` (intermediates in a temp dir)."""
        if not noncommercial_opt_in(opts):
            raise PermissionError(
                "picai_baseline weights are research/non-commercial (trained on PI-CAI data, "
                "CC BY-NC 4.0). Pass accept_noncommercial=True or set "
                "MEDIMG_ACCEPT_NONCOMMERCIAL=1 after reviewing the terms."
            )
        import numpy as np

        input_path = Path(input_path)
        output_dir = Path(output_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"input not found: {input_path.name}")
        sources = find_sequences(input_path, SEQUENCE_PATTERNS, opts.get("sequences"))
        study = check_same_study(sources, require=require_study_uid(opts))
        output_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="rm_prostate_") as tmp:
            tmp_dir = Path(tmp)
            seqs = {k: prepare_image(p, PICAI_FORMATS, tmp_dir / "converted", k) for k, p in sources.items()}
            check_spatial_match(
                {k: read_geometry(v) for k, v in seqs.items()},
                same_grid=False,
                max_center_offset_mm=float(opts.get("max_center_offset_mm", MAX_CENTER_OFFSET_MM)),
            )
            predict: Callable[..., Any] | None = opts.get("predict_fn")
            if predict is not None:
                # Test/extension hook: returns (softmax ZYX array, voxel spacing XYZ in mm).
                softmax, zooms = predict(seqs)
                ref = None
            else:  # pragma: no cover - needs the PI-CAI stack and weights
                softmax, ref = self._upstream_predict(seqs, tmp_dir, opts)
                zooms = ref.GetSpacing()
                # Upstream zeroes predictions outside the central 20x384x384 voxels
                # (far outside the prostate) before candidate extraction.
                from picai_prep.preprocessing import crop_or_pad

                size = softmax.shape
                softmax = crop_or_pad(crop_or_pad(softmax, (20, 384, 384)), size)

        detection_map, method = extract_candidates(np.asarray(softmax), opts.get("threshold", "dynamic"))
        detection_map = np.asarray(detection_map, dtype=np.float32)
        lesions = summarize_detection_map(detection_map, zooms)

        if ref is not None:  # pragma: no cover - needs SimpleITK + real run
            import SimpleITK as sitk

            img = sitk.GetImageFromArray(detection_map)
            img.CopyInformation(ref)
            out_path = output_dir / "cspca_detection_map.mha"
            sitk.WriteImage(img, str(out_path))
        else:
            out_path = output_dir / "cspca_detection_map.npy"
            np.save(out_path, detection_map)

        metadata = {
            "case_likelihood": round(float(detection_map.max()) if detection_map.size else 0.0, 4),
            "lesions": lesions,
            "lesion_extraction": method,
            "sequences_used": list(SEQUENCE_PATTERNS),
            "input_formats": sorted({image_suffix(p) for p in sources.values()}),
            "study_uid_check": study["status"],
            "study_uid_warning": study.get("warning"),
            "spatial_check": "passed",
            "outputs": {"detection_map": out_path.name},
            "license_note": "weights: research/non-commercial (PI-CAI, CC BY-NC 4.0)",
            "upstream": UPSTREAM,
        }
        return RunResult(output_path=out_path, metadata=metadata)
