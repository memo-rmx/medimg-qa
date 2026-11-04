"""Registro de módulos MG (descubierto por ``modules._modality_implementations``)."""

from __future__ import annotations

from ._lazy import LazyImpl

IMPLEMENTATIONS = {
    "mg_density": LazyImpl("medimg_kaggle.qa.mg_qa", "run_density"),
    "mg_mass_calc": LazyImpl("medimg_kaggle.qa.mg_qa", "run_mass_calc"),
    "mg_prior_comparison": LazyImpl("medimg_kaggle.qa.mg_qa", "run_prior_comparison"),
}
