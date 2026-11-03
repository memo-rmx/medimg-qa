"""Dictado radiológico en español con ElevenLabs Scribe.

Flujo: audio -> ``asr`` (ElevenLabs speech-to-text) -> ``commands`` (comandos
dictados y números a texto) -> ``structurer`` (secciones) -> ``schema``
(borrador JSON que requiere validación y firma del radiólogo).
"""

from .commands import apply_commands
from .schema import DISCLAIMER, ReportDraft
from .structurer import structure_report

__all__ = ["apply_commands", "structure_report", "ReportDraft", "DISCLAIMER", "build_draft"]


def build_draft(transcript: str, *, model_id: str | None = None, language_code: str = "es") -> ReportDraft:
    """Convierte una transcripción cruda en un borrador estructurado."""
    text = apply_commands(transcript)
    sections = structure_report(text)
    return ReportDraft.from_sections(
        sections, text=text, transcript=transcript, model_id=model_id, language_code=language_code
    )
