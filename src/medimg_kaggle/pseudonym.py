"""Keyed pseudonyms for identifiers that must not leave the clinic in clear text.

Outputs (result JSONs, the Kaggle manifest) carry ``<prefix>-<hex>`` IDs built
with HMAC-SHA256 instead of file paths, PatientID or DICOM UIDs. The formula,
key variable and prefixes are the ones of the common contract
(``docs/contrato_comun.md``, ``qa/contract.py``), so MG and common pseudonyms
coincide for the same key::

    hmac.new(key, f"{prefix}:{str(value).strip()}".encode(), sha256).hexdigest()[:16]
    -> f"{prefix}-{digest}"

Prefixes: ``pt`` (patient), ``st`` (study), ``se`` (series), ``file`` (path).

The key comes from ``MEDIMG_PSEUDO_KEY``. Without it a random per-process key
is used: pseudonyms are then consistent within one run only and cannot be
linked back to their source by anyone. ``key_mode()`` (``env``/``ephemeral``)
is exported as ``pseudonymization.key``; ``key_id()`` (a short hash of the key)
can go next to it so results made with different keys are never compared by
mistake.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from functools import lru_cache
from typing import Any

ENV_KEY = "MEDIMG_PSEUDO_KEY"
PREFIXES = {"patient": "pt", "study": "st", "series": "se", "file": "file"}


@lru_cache(maxsize=1)
def _ephemeral_key() -> bytes:
    return secrets.token_bytes(32)


def pseudonym_key() -> bytes:
    env = os.environ.get(ENV_KEY, "")
    return env.encode("utf-8") if env else _ephemeral_key()


def key_mode() -> str:
    """``"env"`` when MEDIMG_PSEUDO_KEY is set (stable pseudonyms), else ``"ephemeral"``."""
    return "env" if os.environ.get(ENV_KEY) else "ephemeral"


def is_ephemeral() -> bool:
    return key_mode() == "ephemeral"


def key_id() -> str:
    """Short, non-reversible fingerprint of the active key."""
    return hashlib.sha256(b"medimg-key-id:" + pseudonym_key()).hexdigest()[:12]


def pseudonymization_info() -> dict[str, str]:
    """Block exported as ``pseudonymization`` in results and the manifest."""
    return {"key": key_mode(), "key_id": key_id()}


def pseudonymize(value: Any, prefix: str) -> str | None:
    """Deterministic (for a given key) pseudonym ``<prefix>-<16 hex>``; None/empty -> None."""
    if value is None or str(value).strip() == "":
        return None
    digest = hmac.new(pseudonym_key(), f"{prefix}:{str(value).strip()}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{prefix}-{digest[:16]}"


def scrub(text: str, replacements: dict[str, str]) -> str:
    """Replace every sensitive substring (longest first) with its placeholder."""
    for secret in sorted((s for s in replacements if s), key=len, reverse=True):
        text = text.replace(secret, replacements[secret])
    return text


__all__ = ["ENV_KEY", "PREFIXES", "pseudonym_key", "key_mode", "is_ephemeral", "key_id",
           "pseudonymization_info", "pseudonymize", "scrub"]
