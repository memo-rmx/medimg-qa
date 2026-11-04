"""Registro de módulos RM (descubierto por ``modules._modality_implementations``)."""

from __future__ import annotations

from ._lazy import LazyImpl

IMPLEMENTATIONS = {
    "rm_synthseg_volumetry": LazyImpl("medimg_kaggle.qa.rm", "run_synthseg_volumetry"),
    "rm_brain_tumor": LazyImpl("medimg_kaggle.qa.rm", "run_brain_tumor"),
    "rm_prostate_pirads": LazyImpl("medimg_kaggle.qa.rm", "run_prostate_pirads"),
    "rm_ms_lesions": LazyImpl("medimg_kaggle.qa.rm", "run_ms_lesions"),
}
