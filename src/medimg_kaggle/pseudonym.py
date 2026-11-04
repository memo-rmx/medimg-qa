"""Thin MG-facing layer over the common contract's pseudonymization.

Everything delegates to :mod:`medimg_kaggle.qa.contract` (same key variable
``MEDIMG_PSEUDO_KEY``, same ephemeral per-process key, same HMAC and
prefixes ``pt``/``st``/``se``/``file``), so MG and common pseudonyms coincide.
The only addition is :func:`key_id`, a short non-reversible fingerprint of
the active key exported next to ``pseudonymization.key`` so that results
made with different keys are never compared by mistake.
"""

from __future__ import annotations

import hashlib

from .qa import contract
from .qa.contract import PSEUDO_KEY_ENV as ENV_KEY
from .qa.contract import pseudo_key_mode as key_mode
from .qa.contract import pseudonymize

PREFIXES = {"patient": "pt", "study": "st", "series": "se", "file": "file"}


def is_ephemeral() -> bool:
    return key_mode() == "ephemeral"


def key_id() -> str:
    """Short, non-reversible fingerprint of the active key (contract's key)."""
    return hashlib.sha256(b"medimg-key-id:" + contract._key()).hexdigest()[:12]


def pseudonymization_info() -> dict[str, str]:
    """Block exported as ``pseudonymization`` in MG results and the manifest."""
    return {"method": "hmac-sha256", "key": key_mode(), "key_id": key_id()}


__all__ = ["ENV_KEY", "PREFIXES", "key_mode", "is_ephemeral", "key_id", "pseudonymization_info", "pseudonymize"]
