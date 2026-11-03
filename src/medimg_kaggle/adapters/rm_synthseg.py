"""Real adapter for SynthSeg (github.com/BBillot/SynthSeg).

Upstream SynthSeg is TensorFlow/Keras, not PyTorch (there is no official
PyTorch release), so this adapter drives one of the two upstream
entry points through a subprocess and parses their CSV outputs:

* ``backend="freesurfer"``: ``mri_synthseg`` from FreeSurfer >= 7.3
  (FreeSurfer's own license applies and needs a ``license.txt``).
* ``backend="repo"``: ``python <SynthSeg>/scripts/commands/SynthSeg_predict.py``
  from a clone of the Apache-2.0 repository (2.0/robust weights must be
  copied into ``<SynthSeg>/models`` from the UCL link in the README).

Both accept the same flags (``--i --o --vol --qc --robust --parc --cpu
--threads``). No weights are downloaded by this adapter.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Any

from .base import Adapter, RunResult
from .rm_common import run_command, single_image, which

UPSTREAM = "https://github.com/BBillot/SynthSeg"


def read_synthseg_csv(path: Path | str) -> dict[str, float]:
    """Parse a SynthSeg ``--vol``/``--qc`` CSV (header + one row per subject).

    Returns ``{structure name: value}`` for the first subject row; the
    ``subject`` column is dropped.
    """
    with Path(path).open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r and any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError(f"{path}: expected a header and at least one data row")
    header, values = rows[0], rows[1]
    out: dict[str, float] = {}
    for name, value in zip(header, values):
        name = name.strip()
        if not name or name.lower() == "subject":
            continue
        try:
            out[name] = float(value)
        except ValueError:
            continue
    return out


class SynthSegAdapter(Adapter):
    """Whole-brain parcellation + volumes (+ QC scores) with upstream SynthSeg."""

    model_id = "synthseg"

    def build_command(self, image: Path, seg: Path, vol: Path, qc: Path, **opts: Any) -> list[str]:
        backend = opts.get("backend") or ("freesurfer" if which("mri_synthseg") else "repo")
        if backend == "freesurfer":
            cmd = ["mri_synthseg"]
        elif backend == "repo":
            repo = opts.get("synthseg_repo") or os.environ.get("SYNTHSEG_REPO")
            if not repo:
                raise RuntimeError(
                    "SynthSeg not found: install FreeSurfer (`mri_synthseg`) or clone "
                    f"{UPSTREAM} and pass synthseg_repo=/path (or set SYNTHSEG_REPO)."
                )
            script = Path(repo) / "scripts" / "commands" / "SynthSeg_predict.py"
            cmd = [opts.get("python") or sys.executable, str(script)]
        else:
            raise ValueError(f"unknown SynthSeg backend {backend!r} (use 'freesurfer' or 'repo')")

        cmd += ["--i", str(image), "--o", str(seg), "--vol", str(vol), "--qc", str(qc)]
        if opts.get("robust", True):
            cmd.append("--robust")
        if opts.get("parc", False):
            cmd.append("--parc")
        if opts.get("ct", False):
            cmd.append("--ct")
        if opts.get("device", "gpu") == "cpu" or opts.get("cpu", False):
            cmd.append("--cpu")
        if opts.get("threads"):
            cmd += ["--threads", str(int(opts["threads"]))]
        return cmd

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        input_path = Path(input_path)
        output_dir = Path(output_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"input not found: {input_path}")
        output_dir.mkdir(parents=True, exist_ok=True)

        image = single_image(input_path, preferred=("t1", "t1w", "mprage", "flair", "t2"))
        seg = output_dir / "synthseg.nii.gz"
        vol = output_dir / "volumes.csv"
        qc = output_dir / "qc.csv"
        cmd = self.build_command(image, seg, vol, qc, **opts)
        log = run_command(cmd)

        if not vol.exists():
            raise RuntimeError(f"SynthSeg finished but did not write {vol}:\n{log[-2000:]}")
        volumes = read_synthseg_csv(vol)
        qc_scores = read_synthseg_csv(qc) if qc.exists() else {}
        metadata = {
            "input_image": str(image),
            "backend": cmd[0] if cmd[0] == "mri_synthseg" else "repo",
            "robust": bool(opts.get("robust", True)),
            "parc": bool(opts.get("parc", False)),
            "volumes_mm3": volumes,
            "qc_scores": qc_scores,
            "volumes_csv": str(vol),
            "qc_csv": str(qc) if qc.exists() else None,
            "upstream": UPSTREAM,
        }
        return RunResult(output_path=seg, metadata=metadata)
