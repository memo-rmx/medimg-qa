"""Keyed pseudonyms for identifiers that must not leave the clinic in clear text.

Outputs (result JSONs, the Kaggle manifest) carry ``<kind>-<hex>`` IDs built
with HMAC-SHA256 instead of file paths, PatientID or DICOM UIDs.

The key comes from ``MEDIMG_PSEUDONYM_KEY``. Without it a random per-process
key is used: pseudonyms are then consistent within one run only and cannot be
linked back to their source by anyone. ``key_id()`` (a short hash of the key)
is stored next to pseudonyms so results made with different keys are never
compared by mistake.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from functools import lru_cache

ENV_KEY = "MEDIMG_PSEUDONYM_KEY"


@lru_cache(maxsize=1)
def _ephemeral_key() -> bytes:
    return secrets.token_bytes(32)


def pseudonym_key() -> bytes:
    env = os.environ.get(ENV_KEY, "")
    return env.encode("utf-8") if env else _ephemeral_key()


def is_ephemeral() -> bool:
    return not os.environ.get(ENV_KEY)


def key_id() -> str:
    """Short, non-reversible fingerprint of the active key."""
    return hashlib.sha256(b"medimg-key-id:" + pseudonym_key()).hexdigest()[:12]


def pseudonymize(value: str, kind: str) -> str:
    """Deterministic (for a given key) pseudonym ``<kind>-<16 hex>`` for ``value``."""
    digest = hmac.new(pseudonym_key(), f"{kind}:{value}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{kind}-{digest[:16]}"


def scrub(text: str, replacements: dict[str, str]) -> str:
    """Replace every sensitive substring (longest first) with its placeholder."""
    for secret in sorted((s for s in replacements if s), key=len, reverse=True):
        text = text.replace(secret, replacements[secret])
    return text


__all__ = ["ENV_KEY", "pseudonym_key", "is_ephemeral", "key_id", "pseudonymize", "scrub"]
