"""Shared helpers for the RM (MRI) adapters.

Multi-sequence MRI studies (BraTS, PI-CAI, LST-AI) are passed as a *study
directory* holding one NIfTI/MHA file per sequence; ``find_sequences`` picks
each sequence by filename keyword. Everything heavy (numpy, nibabel, scipy)
is imported lazily so importing this module costs nothing.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

IMAGE_SUFFIXES = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd", ".mgz")


class MissingSequenceError(FileNotFoundError):
    """A required MRI sequence could not be found in the study directory."""


def _is_image(path: Path) -> bool:
    return path.is_file() and path.name.lower().endswith(IMAGE_SUFFIXES)


def _stem(path: Path) -> str:
    name = path.name.lower()
    for suffix in IMAGE_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _tokens(stem: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", stem) if t]


def find_sequences(
    study_path: Path | str,
    patterns: Mapping[str, Sequence[str]],
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Map sequence name -> image path inside ``study_path``.

    ``patterns`` maps each required sequence to filename tokens tried in
    order, e.g. ``{"t1c": ["t1c", "t1ce", "t1gd"], "t1": ["t1", "t1w"]}``.
    A token matches a whole ``_``/``-``/``.``-separated part of the filename
    stem (so ``t1`` does not match ``t1c``), or the full stem. Explicit
    ``overrides`` (sequence -> path) win over discovery. Each file is used
    for at most one sequence.
    """
    study_path = Path(study_path)
    overrides = dict(overrides or {})
    found: dict[str, Path] = {}
    for name, path in overrides.items():
        if path:
            found[name] = Path(path)

    if not study_path.is_dir():
        raise MissingSequenceError(
            f"expected a study directory with one image per sequence "
            f"({', '.join(patterns)}), got {study_path}"
        )
    candidates = sorted(p for p in study_path.rglob("*") if _is_image(p))
    used = {p.resolve() for p in found.values()}
    for name, tokens in patterns.items():
        if name in found:
            continue
        for token in tokens:
            match = next(
                (
                    p
                    for p in candidates
                    if p.resolve() not in used and (token in _tokens(_stem(p)) or _stem(p) == token)
                ),
                None,
            )
            if match is not None:
                found[name] = match
                used.add(match.resolve())
                break

    missing = [name for name in patterns if name not in found]
    if missing:
        names = ", ".join(p.name for p in candidates) or "none"
        raise MissingSequenceError(
            f"missing sequence(s) {missing} in {study_path} (image files found: {names}). "
            f"Name files with one of the tokens {dict((m, list(patterns[m])) for m in missing)} "
            f"or pass explicit paths."
        )
    return {name: found[name] for name in patterns}


def single_image(study_path: Path | str, preferred: Iterable[str] = ()) -> Path:
    """Return a NIfTI/MGZ file: the path itself, or the best match in a directory."""
    study_path = Path(study_path)
    if study_path.is_file():
        return study_path
    if not study_path.is_dir():
        raise FileNotFoundError(f"input not found: {study_path}")
    candidates = sorted(p for p in study_path.rglob("*") if _is_image(p))
    for token in preferred:
        for p in candidates:
            if token in _tokens(_stem(p)):
                return p
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f"no NIfTI/MGZ image under {study_path}; convert DICOM first (e.g. `dcm2niix`)."
        )
    raise FileNotFoundError(
        f"ambiguous input: {len(candidates)} images under {study_path} and none matches {list(preferred)}"
    )


def run_command(cmd: Sequence[str], env: Mapping[str, str] | None = None, cwd: Path | None = None) -> str:
    """Run an upstream CLI, raising RuntimeError with its output on failure."""
    full_env = {**os.environ, **(env or {})}
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=full_env,
            cwd=str(cwd) if cwd else None,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"command not found: {cmd[0]!r}. Is the upstream tool installed?") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed with exit code {proc.returncode}:\n{proc.stdout}")
    return proc.stdout or ""


def which(executable: str) -> str | None:
    return shutil.which(executable)


def connected_components(mask: Any, connectivity: int = 26) -> tuple[Any, int]:
    """Label connected components of a 3D boolean mask (scipy.ndimage)."""
    import numpy as np

    try:
        from scipy import ndimage
    except ImportError as exc:  # pragma: no cover - scipy is in the dev/rm extras
        raise RuntimeError("scipy is required for lesion counting: `pip install scipy`.") from exc
    if connectivity not in (6, 18, 26):
        raise ValueError("connectivity must be 6, 18 or 26")
    rank = {6: 1, 18: 2, 26: 3}[connectivity]
    structure = ndimage.generate_binary_structure(3, rank)
    labels, n = ndimage.label(np.asarray(mask, dtype=bool), structure=structure)
    return labels, int(n)


def voxel_volume_mm3(zooms: Sequence[float]) -> float:
    vol = 1.0
    for z in list(zooms)[:3]:
        vol *= float(z)
    return vol


def noncommercial_opt_in(opts: Mapping[str, Any]) -> bool:
    """True when the caller explicitly accepted non-commercial model terms."""
    if opts.get("accept_noncommercial"):
        return True
    return os.environ.get("MEDIMG_ACCEPT_NONCOMMERCIAL", "") == "1"
