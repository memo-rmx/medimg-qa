"""Modelo de salida JSON del borrador de informe dictado."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

DISCLAIMER = (
    "BORRADOR generado automáticamente a partir de un dictado (ASR + reglas). "
    "Requiere revisión, validación y firma del radiólogo responsable antes de "
    "cualquier uso clínico. No es un dispositivo médico."
)


@dataclass
class ReportDraft:
    indicacion: str = ""
    tecnica: str = ""
    hallazgos: str = ""
    impresion: str = ""
    recomendacion: str = ""
    sin_seccion: str = ""
    texto: str = ""
    transcripcion: str = ""
    modelo_asr: str | None = None
    idioma: str = "es"
    draft: bool = True
    requiere_firma_radiologo: bool = True
    aviso: str = DISCLAIMER
    advertencias: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Un dictado automático nunca es un informe final.
        self.draft = True
        self.requiere_firma_radiologo = True
        self.aviso = DISCLAIMER

    @classmethod
    def from_sections(
        cls,
        sections: dict[str, str],
        *,
        text: str = "",
        transcript: str = "",
        model_id: str | None = None,
        language_code: str = "es",
    ) -> "ReportDraft":
        d = cls(
            indicacion=sections.get("indicacion", ""),
            tecnica=sections.get("tecnica", ""),
            hallazgos=sections.get("hallazgos", ""),
            impresion=sections.get("impresion", ""),
            recomendacion=sections.get("recomendacion", ""),
            sin_seccion=sections.get("sin_seccion", ""),
            texto=text,
            transcripcion=transcript,
            modelo_asr=model_id,
            idioma=language_code,
        )
        for k in ("hallazgos", "impresion"):
            if not getattr(d, k):
                d.advertencias.append(f"sección '{k}' vacía o no dictada")
        return d

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)
