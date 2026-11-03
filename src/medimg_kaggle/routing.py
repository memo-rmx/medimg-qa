"""Maps DICOM Modality tags to this project's QA module domains."""

from __future__ import annotations

#: DICOM Modality -> catalog/modules domain (tc/rm/rx/mg/eco).
MODALITY_TO_DOMAIN: dict[str, str] = {
    "CT": "tc",
    "MR": "rm",
    "CR": "rx",
    "DX": "rx",
    "MG": "mg",
    "US": "eco",
}


def domain_for_modality(dicom_modality: str | None) -> str | None:
    """Return the QA domain (tc/rm/rx/mg/eco) for a DICOM Modality value, or None if unmapped."""
    if not dicom_modality:
        return None
    return MODALITY_TO_DOMAIN.get(dicom_modality.strip().upper())
