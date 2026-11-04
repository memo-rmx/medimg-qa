"""MS lesion segmentation with LST-AI (github.com/CompImg/LST-AI).

LST-AI v2 runs a 3-model PyTorch 3D U-Net ensemble (MIT license, weights
released as ``.pt`` on the project's GitHub ``v2.0.0-data`` release and
downloaded by LST-AI itself on first use). This adapter calls the upstream
``lst`` CLI and then counts/measures lesions on the FLAIR-space mask:

    lst --t1 T1 --flair FLAIR --output OUT --temp TMP --device {0|cpu}

Outputs read back (names from upstream ``lst_ai/lst``):
``space-flair_seg-lst.nii.gz`` (binary mask), ``space-flair_desc-annotated_seg-lst.nii.gz``
(1 periventricular, 2 juxtacortical, 3 subcortical, 4 infratentorial),
``lesion_stats.csv`` and ``annotated_lesion_stats.csv``.
"""

from __future__ import annotations

import csv
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .base import Adapter, RunResult
from .rm_common import (
    check_same_study,
    connected_components,
    find_sequences,
    image_suffix,
    prepare_image,
    require_study_uid,
    run_command,
    voxel_volume_mm3,
)

UPSTREAM = "https://github.com/CompImg/LST-AI"
SEG_NAME = "space-flair_seg-lst.nii.gz"
ANNOTATED_NAME = "space-flair_desc-annotated_seg-lst.nii.gz"
ANNOTATED_STATS = "annotated_lesion_stats.csv"
#: LST-AI / HD-BET expect gzipped NIfTI; other formats are converted first.
LST_FORMATS = (".nii.gz",)
LOCATION_LABELS = {1: "periventricular", 2: "juxtacortical", 3: "subcortical", 4: "infratentorial"}

SEQUENCE_PATTERNS = {
    "flair": ["flair", "t2f", "flair3d"],
    "t1": ["t1", "t1w", "mprage", "t1n"],
}


def lesion_summary(mask: Any, zooms: Any, min_volume_mm3: float = 0.0, connectivity: int = 26) -> dict[str, Any]:
    """Count lesions (connected components) and their volumes on a binary mask."""
    import numpy as np

    mask = np.asarray(mask) > 0
    vox = voxel_volume_mm3(zooms)
    labels, n = connected_components(mask, connectivity)
    sizes = np.bincount(labels.ravel())[1:] if n else np.array([], dtype=int)
    vols = [float(s) * vox for s in sizes if float(s) * vox >= min_volume_mm3]
    return {
        "lesion_count": len(vols),
        "total_volume_ml": round(sum(vols) / 1000.0, 3),
        "lesion_volumes_mm3": sorted((round(v, 1) for v in vols), reverse=True),
        "min_volume_mm3": min_volume_mm3,
        "connectivity": connectivity,
    }


def location_counts(annotated: Any, connectivity: int = 26) -> dict[str, int]:
    """Lesion counts per McDonald location from LST-AI's annotated mask."""
    import numpy as np

    annotated = np.asarray(annotated)
    return {
        name: connected_components(annotated == value, connectivity)[1]
        for value, name in LOCATION_LABELS.items()
    }


def read_annotated_stats(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with Path(path).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            region = (row.get("Region") or "").strip().lower()
            if region:
                out[region] = {k: float(v) for k, v in row.items() if k != "Region" and v not in (None, "")}
    return out


class LstAiAdapter(Adapter):
    """Runs upstream LST-AI on a T1w + FLAIR pair and summarises lesion load."""

    model_id = "ms_lesion_seg"

    def build_command(self, seqs: dict[str, Path], out_dir: Path, tmp_dir: Path, opts: dict[str, Any]) -> list[str]:
        device = opts.get("device", "gpu")
        cmd = [
            str(opts.get("lst_executable", "lst")),
            "--t1", str(seqs["t1"]), "--flair", str(seqs["flair"]),
            "--output", str(out_dir), "--temp", str(tmp_dir),
            "--device", "cpu" if device == "cpu" else str(opts.get("gpu_id", 0)),
        ]
        if opts.get("segment_only"):
            cmd.append("--segment_only")
        if opts.get("stripped"):
            cmd.append("--stripped")
        if opts.get("threshold") is not None:
            cmd += ["--threshold", str(opts["threshold"])]
        if opts.get("fast_mode"):
            cmd.append("--fast-mode")
        return cmd

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        """Copies only the FLAIR-space masks to ``output_dir``.

        LST-AI's --output and --temp (skull-stripped / MNI-registered copies of
        the inputs) live in a temporary directory that is removed afterwards.
        T1w and FLAIR need not share a grid: LST-AI registers them itself.
        """
        import nibabel as nib
        import numpy as np

        input_path = Path(input_path)
        output_dir = Path(output_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"input not found: {input_path.name}")
        sources = find_sequences(input_path, SEQUENCE_PATTERNS, opts.get("sequences"))
        study = check_same_study(sources, require=require_study_uid(opts))
        output_dir.mkdir(parents=True, exist_ok=True)
        conn = int(opts.get("connectivity", 26))

        with tempfile.TemporaryDirectory(prefix="rm_ms_lesions_") as tmp:
            tmp_dir = Path(tmp)
            seqs = {k: prepare_image(p, LST_FORMATS, tmp_dir / "converted", k) for k, p in sources.items()}
            lst_out, lst_tmp = tmp_dir / "lst_output", tmp_dir / "lst_temp"
            lst_out.mkdir()
            lst_tmp.mkdir()
            run_command(self.build_command(seqs, lst_out, lst_tmp, opts))

            if not (lst_out / SEG_NAME).exists():
                raise RuntimeError(f"LST-AI finished but {SEG_NAME} is missing")
            seg = nib.load(str(lst_out / SEG_NAME))
            summary = lesion_summary(np.asarray(seg.get_fdata()), seg.header.get_zooms()[:3],
                                     float(opts.get("min_lesion_volume_mm3", 0.0)), conn)
            outputs = {"segmentation": SEG_NAME}
            shutil.copyfile(lst_out / SEG_NAME, output_dir / SEG_NAME)
            if (lst_out / ANNOTATED_NAME).exists():
                ann = nib.load(str(lst_out / ANNOTATED_NAME))
                summary["by_location"] = location_counts(np.asarray(ann.get_fdata()).round().astype(int), conn)
                shutil.copyfile(lst_out / ANNOTATED_NAME, output_dir / ANNOTATED_NAME)
                outputs["annotated_segmentation"] = ANNOTATED_NAME
            if (lst_out / ANNOTATED_STATS).exists():
                summary["upstream_annotated_stats"] = read_annotated_stats(lst_out / ANNOTATED_STATS)

        metadata = {
            **summary,
            "sequences_used": list(SEQUENCE_PATTERNS),
            "input_formats": sorted({image_suffix(p) for p in sources.values()}),
            "converted_to_nifti": sorted(k for k, p in sources.items() if image_suffix(p) not in LST_FORMATS),
            "study_uid_check": study["status"],
            "study_uid_warning": study.get("warning"),
            "outputs": outputs,
            "upstream": UPSTREAM,
        }
        return RunResult(output_path=output_dir / SEG_NAME, metadata=metadata)
