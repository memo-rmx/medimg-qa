"""Common contract shared by every QA module (see docs/contrato_comun.md).

Three rules every module follows:

1. **Identity** - a study that is compared with another one carries an
   ``identity`` block with *pseudonymized* ids only::

       {"identity": {"patient_pseudo_id": "pt-3f9a...", "study_pseudo_id": "st-81c2..."}}

   :func:`check_same_subject` only allows a comparison it can prove: both
   sides must carry ``patient_pseudo_id`` (equal) and ``study_pseudo_id``
   (different). Anything else - a missing id on either side, different
   patients, a "prior" that is the same study, or ids that look like raw
   DICOM UIDs (not pseudonymized) - is rejected with ``IdentityError``.

2. **Pseudonymization before export** - UIDs, PatientID and file paths never
   leave a module in clear: :func:`pseudonymize` maps them to
   ``<prefix>-<hmac>``. The key comes from ``MEDIMG_PSEUDO_KEY`` (stable
   pseudonyms across runs, e.g. to link current/prior studies); without it an
   ephemeral per-process key is used (consistent within one run, unlinkable
   across runs). Free text that may quote inputs (error messages, logs) goes
   through :func:`scrub_text` first (errors: :func:`error_fields`), and
   per-case ids come from :func:`case_pseudo_id`. Structured results are
   exported through the allowlist in :mod:`medimg_kaggle.qa.export`.

3. **Licenses** - before a module touches a model, it goes through
   :func:`medimg_kaggle.qa.license_audit.ensure_model_allowed` (wired into
   ``modules.run_module`` and the Kaggle runner): ``non_commercial``,
   ``gated`` and ``default_enabled: false`` entries are refused unless the
   caller opts in explicitly.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from collections.abc import Mapping
from pathlib import Path, PurePath
from typing import Any

IDENTITY_KEYS = ("patient_pseudo_id", "study_pseudo_id")
PSEUDO_KEY_ENV = "MEDIMG_PSEUDO_KEY"

_RAW_UID_RE = re.compile(r"^\d+(\.\d+)+$")
_EPHEMERAL_KEY = secrets.token_bytes(32)
# Absolute paths (POSIX, home-relative, Windows drive/UNC) inside free text.
_ABS_PATH_RE = re.compile(r"(?<![\w.~:/\\-])(?:[A-Za-z]:[\\/]|\\\\|~?/)[^\s'\"<>|,;:()\[\]{}]+")
# UID-shaped tokens (three or more dot-separated numbers) inside free text.
UID_IN_TEXT_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+){2,}(?!\w)")
PATH_PLACEHOLDER = "<path>"
UID_PLACEHOLDER = "<uid>"


class IdentityError(ValueError):
    """Raised when two studies cannot be compared under the identity contract."""


# ------------------------------------------------------------------ pseudonymization
def pseudo_key_mode() -> str:
    """``"env"`` when MEDIMG_PSEUDO_KEY is set (stable pseudonyms), else ``"ephemeral"``."""
    return "env" if os.environ.get(PSEUDO_KEY_ENV) else "ephemeral"


def _key() -> bytes:
    env = os.environ.get(PSEUDO_KEY_ENV)
    return env.encode("utf-8") if env else _EPHEMERAL_KEY


def pseudonymize(value: Any, prefix: str = "id", length: int = 16) -> str | None:
    """Keyed, irreversible pseudonym ``<prefix>-<hex>`` for ``value`` (None stays None)."""
    if value is None or str(value).strip() == "":
        return None
    digest = hmac.new(_key(), f"{prefix}:{str(value).strip()}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{prefix}-{digest[:length]}"


def looks_like_raw_uid(value: Any) -> bool:
    """True for values shaped like a DICOM UID (digits and dots), i.e. not pseudonymized."""
    return bool(_RAW_UID_RE.match(str(value).strip()))


def case_pseudo_id(relative_path: str | PurePath) -> str:
    """Pseudonymous id (``file-<hmac>``) of an input, from its path *relative to the dataset*.

    Used as the per-case output folder name and as ``input`` in exported
    manifests, so neither leaks the original file/folder names.
    """
    rel = PurePath(relative_path).as_posix() or "."
    return pseudonymize(rel, "file")  # type: ignore[return-value]  # rel is never empty


def input_replacements(input_path: str | Path, dataset_dir: str | Path, *, stems: bool = True) -> dict[str, str]:
    """Literal strings derived from an input that :func:`scrub_text` must hide.

    Covers the absolute and dataset-relative path of the input, every path
    component and its stem (e.g. ``SYNTH-PATIENT-42_case``, ``IM0001``), and
    the dataset directory itself. ``stems=False`` leaves bare stems out (for
    structured results, where a short stem could clash with a legitimate key).
    """
    input_path, dataset_dir = Path(input_path), Path(dataset_dir)
    out: dict[str, str] = {}
    try:
        rel = input_path.relative_to(dataset_dir)
    except ValueError:
        rel = PurePath(input_path.name)
    for part in rel.parts:
        out[part] = "<input>"
        stem = part.split(".")[0]
        if stems and stem:
            out[stem] = "<input>"
    if rel.parts:
        out[rel.as_posix()] = "<input>"
        out[str(rel)] = "<input>"
    for variant in {str(input_path), str(input_path.resolve())}:
        out[variant] = "<input>"
    for variant in {str(dataset_dir), str(dataset_dir.resolve())}:
        out[variant] = "<dataset>"
    return out


def scrub_text(text: Any, replacements: Mapping[str, str] | None = None, *, generic: bool = True) -> str:
    """Remove input-derived names, file-system paths and UIDs from free text.

    1. every literal in ``replacements`` (longest first, whole tokens only)
       becomes its placeholder - see :func:`input_replacements`;
    2. with ``generic`` (default), any remaining absolute path becomes
       ``<path>`` and any UID-shaped token (``1.2.840...``) becomes ``<uid>``.
    """
    text = "" if text is None else str(text)
    literals = sorted((k for k in (replacements or {}) if k and k.strip()), key=len, reverse=True)
    if literals:
        pattern = re.compile(
            r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(k) for k in literals) + r")(?![A-Za-z0-9])"
        )
        text = pattern.sub(lambda m: replacements[m.group(0)], text)  # type: ignore[index]
    if generic:
        text = _ABS_PATH_RE.sub(PATH_PLACEHOLDER, text)
        text = UID_IN_TEXT_RE.sub(UID_PLACEHOLDER, text)
    return text


def scrub_obj(obj: Any, replacements: Mapping[str, str] | None = None, *, generic: bool = False) -> Any:
    """Apply :func:`scrub_text` to every string (and dict key) of a JSON-like object."""
    if isinstance(obj, str):
        return scrub_text(obj, replacements, generic=generic)
    if isinstance(obj, PurePath):
        return scrub_text(str(obj), replacements, generic=generic)
    if isinstance(obj, Mapping):
        return {scrub_obj(k, replacements, generic=generic) if isinstance(k, str) else k:
                scrub_obj(v, replacements, generic=generic) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub_obj(v, replacements, generic=generic) for v in obj]
    return obj


def describe_exception(exc: BaseException, replacements: Mapping[str, str] | None = None) -> dict[str, str]:
    """Exportable view of an exception: its type name and a scrubbed message (no traceback)."""
    return {"type": type(exc).__name__, "message": scrub_text(exc, replacements)}


def error_fields(exc: BaseException, replacements: Mapping[str, str] | None = None) -> dict[str, str]:
    """Manifest fields for a failed case: ``{"status": "error", "error_type", "error"}``.

    ``error`` is ``"<Type>: <scrubbed message>"``; no traceback is ever exported.
    Shared by the Kaggle runner and any other exporter of errors.
    """
    err = describe_exception(exc, replacements)
    return {"status": "error", "error_type": err["type"], "error": f"{err['type']}: {err['message']}"}


# ------------------------------------------------------------------ identity
def extract_identity(study: dict[str, Any]) -> dict[str, str | None]:
    """Return the ``identity`` block of a study, validated (raises IdentityError)."""
    block = study.get("identity") or {}
    if not isinstance(block, dict):
        raise IdentityError("'identity' must be an object with patient_pseudo_id/study_pseudo_id")
    out: dict[str, str | None] = {}
    for key in IDENTITY_KEYS:
        value = block.get(key)
        if value is None or str(value).strip() == "":
            out[key] = None
            continue
        value = str(value).strip()
        if looks_like_raw_uid(value):
            raise IdentityError(f"identity.{key} looks like a raw DICOM UID; pseudonymize it before export")
        out[key] = value
    return out


def check_same_subject(current: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
    """Apply the identity contract to a current/prior pair.

    The comparison is allowed only when it can be proven valid: both sides
    carry a pseudonymized ``patient_pseudo_id`` (and they are equal) and a
    pseudonymized ``study_pseudo_id`` (and they differ). Returns
    ``{"status": "verified", ...}``; raises :class:`IdentityError` when an id
    is missing on either side, for different patients, when both sides are
    the same study, or for ids shaped like raw DICOM UIDs.
    """
    cur, pri = extract_identity(current), extract_identity(prior)
    missing = [f"{side}.{key}" for side, ident in (("current", cur), ("prior", pri))
               for key in IDENTITY_KEYS if not ident[key]]
    if missing:
        raise IdentityError(
            "identity incomplete: missing " + ", ".join(missing)
            + "; cannot verify that current and prior are different studies of the same patient; refusing to compare"
        )
    cp, pp = cur["patient_pseudo_id"], pri["patient_pseudo_id"]
    if cp != pp:
        raise IdentityError("current and prior belong to different patients (patient_pseudo_id differs); refusing to compare")
    cs, ps = cur["study_pseudo_id"], pri["study_pseudo_id"]
    if cs == ps:
        raise IdentityError("current and prior carry the same study_pseudo_id; the prior must be a different study")
    return {
        "status": "verified",
        "patient_pseudo_id": cp,
        "current_study_pseudo_id": cs,
        "prior_study_pseudo_id": ps,
    }


__all__ = [
    "IDENTITY_KEYS",
    "PSEUDO_KEY_ENV",
    "IdentityError",
    "pseudo_key_mode",
    "pseudonymize",
    "case_pseudo_id",
    "input_replacements",
    "scrub_text",
    "scrub_obj",
    "describe_exception",
    "error_fields",
    "UID_IN_TEXT_RE",
    "looks_like_raw_uid",
    "extract_identity",
    "check_same_subject",
]
