"""Common contract shared by every QA module (see docs/contrato_comun.md).

Three rules every module follows:

1. **Identity** - a study that is compared with another one carries an
   ``identity`` block with *pseudonymized* ids only::

       {"identity": {"patient_pseudo_id": "pt-3f9a...", "study_pseudo_id": "st-81c2..."}}

   :func:`check_same_subject` rejects (``IdentityError``) studies of different
   patients, a "prior" that is the same study, and ids that look like raw
   DICOM UIDs (not pseudonymized). When the patient id is missing on either
   side the comparison is allowed but reported as ``unverified``.

2. **Pseudonymization before export** - UIDs, PatientID and file paths never
   leave a module in clear: :func:`pseudonymize` maps them to
   ``<prefix>-<hmac>``. The key comes from ``MEDIMG_PSEUDO_KEY`` (stable
   pseudonyms across runs, e.g. to link current/prior studies); without it an
   ephemeral per-process key is used (consistent within one run, unlinkable
   across runs).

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
from typing import Any

IDENTITY_KEYS = ("patient_pseudo_id", "study_pseudo_id")
PSEUDO_KEY_ENV = "MEDIMG_PSEUDO_KEY"

_RAW_UID_RE = re.compile(r"^\d+(\.\d+)+$")
_EPHEMERAL_KEY = secrets.token_bytes(32)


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

    Returns ``{"status": "verified"|"unverified", ...}``; raises
    :class:`IdentityError` for different patients or when both sides are the
    same study.
    """
    cur, pri = extract_identity(current), extract_identity(prior)
    cs, ps = cur["study_pseudo_id"], pri["study_pseudo_id"]
    if cs and ps and cs == ps:
        raise IdentityError("current and prior carry the same study_pseudo_id; the prior must be a different study")
    cp, pp = cur["patient_pseudo_id"], pri["patient_pseudo_id"]
    if cp and pp and cp != pp:
        raise IdentityError("current and prior belong to different patients (patient_pseudo_id differs); refusing to compare")

    missing = [side for side, ident in (("current", cur), ("prior", pri)) if not ident["patient_pseudo_id"]]
    return {
        "status": "unverified" if missing else "verified",
        "patient_pseudo_id": cp or pp,
        "current_study_pseudo_id": cs,
        "prior_study_pseudo_id": ps,
        "missing_patient_id": missing,
    }


__all__ = [
    "IDENTITY_KEYS",
    "PSEUDO_KEY_ENV",
    "IdentityError",
    "pseudo_key_mode",
    "pseudonymize",
    "looks_like_raw_uid",
    "extract_identity",
    "check_same_subject",
]
