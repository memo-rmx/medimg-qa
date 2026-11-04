"""Registro de módulos ECO (descubierto por ``modules._modality_implementations``)."""

from __future__ import annotations

from ._lazy import LazyImpl

IMPLEMENTATIONS = {
    "eco_technical_qa": LazyImpl("medimg_kaggle.qa.eco", "run_technical_qa"),
    "eco_thyroid_tirads": LazyImpl("medimg_kaggle.qa.eco", "run_thyroid_tirads"),
    "eco_echo_ef": LazyImpl("medimg_kaggle.qa.eco", "run_echo_ef"),
}
