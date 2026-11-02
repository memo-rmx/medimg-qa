"""Abstract adapter interface that every model runner implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RunResult:
    """Outcome of an adapter run."""

    output_path: Path
    metadata: dict[str, Any] = field(default_factory=dict)


class Adapter(ABC):
    """Runs one cataloged model's upstream implementation against an input scan."""

    #: catalog id this adapter implements, set by subclasses.
    model_id: str = ""

    @abstractmethod
    def run(self, input_path: Path, output_dir: Path, **opts: Any) -> RunResult:
        """Run the model.

        Args:
            input_path: a NIfTI file (``.nii``/``.nii.gz``) or a directory of DICOM files.
            output_dir: directory to write outputs into; created if missing.
            **opts: model-specific options (e.g. ``task``, ``fast``, ``device``).
        """
        raise NotImplementedError
