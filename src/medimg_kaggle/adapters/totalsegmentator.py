"""Real adapter for TotalSegmentator (github.com/wasserth/TotalSegmentator).

Calls the upstream ``totalsegmentator`` PyPI package directly; the import is
lazy so the rest of this project works without the (heavy) dependency
installed, e.g. in unit tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import Adapter, RunResult


#: Extra upstream ``totalsegmentator()`` kwargs forwarded when provided.
#: ``license_number`` is only needed for license-gated subtasks (e.g.
#: ``coronary_arteries``); never set it by default.
_PASSTHROUGH = ("roi_subset", "license_number")


class TotalSegmentatorAdapter(Adapter):
    """Runs upstream TotalSegmentator v2 on a NIfTI file or DICOM directory."""

    model_id = "totalsegmentator"

    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        try:
            from totalsegmentator.python_api import totalsegmentator
        except ImportError as exc:  # pragma: no cover - exercised via mocks in tests
            raise RuntimeError(
                "TotalSegmentator is not installed. Install the upstream package with "
                "`pip install TotalSegmentator` (see models/catalog.yaml:totalsegmentator)."
            ) from exc

        input_path = Path(input_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if not input_path.exists():
            raise FileNotFoundError(f"input not found: {input_path}")

        # A directory input is treated as a DICOM series; TotalSegmentator's
        # python API converts it internally. A file input is NIfTI.
        is_dicom_dir = input_path.is_dir()

        task = opts.get("task", "total")
        fast = bool(opts.get("fast", False))
        device = opts.get("device", "gpu")
        ml = bool(opts.get("ml", False))

        # Optional upstream kwargs forwarded only when given (keeps the call
        # signature minimal for older TotalSegmentator versions).
        extra = {k: opts[k] for k in _PASSTHROUGH if opts.get(k) is not None}

        # With ml=True upstream writes a single file at `output`, so pass a filename.
        target = output_dir / "segmentations.nii.gz" if ml else output_dir
        totalsegmentator(
            input=str(input_path),
            output=str(target),
            task=task,
            fast=fast,
            device=device,
            ml=ml,
            quiet=opts.get("quiet", False),
            **extra,
        )

        metadata = {
            "task": task,
            "fast": fast,
            "device": device,
            "ml": ml,
            "input_kind": "dicom_dir" if is_dicom_dir else "nifti",
            "roi_subset": extra.get("roi_subset"),
            "upstream": "https://github.com/wasserth/TotalSegmentator",
        }
        return RunResult(output_path=target, metadata=metadata)
