"""Divide el texto del informe en secciones usando los encabezados como anclas.

Encabezados reconocidos (con o sin tildes, mayúsculas indistintas, singular o
plural): Indicación, Técnica, Hallazgos, Impresión (o Impresión diagnóstica)
y Recomendación. Un encabezado cuenta como ancla si va seguido de ``:`` o si
está al inicio del texto, de una línea o de una oración (tras ``.``). Así,
"la técnica fue adecuada" dentro de una oración no abre una sección.

Cada sección comienza con mayúscula. El texto anterior al primer encabezado queda en ``sin_seccion``. Si una
sección se repite, su contenido se concatena.
"""

from __future__ import annotations

import re

SECTIONS = ("indicacion", "tecnica", "hallazgos", "impresion", "recomendacion")

_HEADING_RE = re.compile(
    r"\b(?P<h>"
    r"(?P<indicacion>indicaci[oó]n(?:es)?)"
    r"|(?P<tecnica>t[eé]cnica)"
    r"|(?P<hallazgos>hallazgos?)"
    r"|(?P<impresion>impresi[oó]n(?:\s+diagn[oó]stica)?)"
    r"|(?P<recomendacion>recomendaci[oó]n(?:es)?)"
    r")\b(?P<colon>\s*:)?",
    re.IGNORECASE,
)


def _is_anchor(text: str, m: re.Match[str]) -> bool:
    if m.group("colon"):
        return True
    before = text[: m.start()].rstrip(" \t")
    return before == "" or before.endswith(("\n", "."))


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def structure_report(text: str) -> dict[str, str]:
    """Devuelve ``{seccion: texto}`` con todas las claves de ``SECTIONS`` más ``sin_seccion``."""
    anchors: list[tuple[str, int, int]] = []
    for m in _HEADING_RE.finditer(text):
        if _is_anchor(text, m):
            name = next(k for k in SECTIONS if m.group(k))
            anchors.append((name, m.start(), m.end()))
    out = {k: "" for k in SECTIONS}
    out["sin_seccion"] = text[: anchors[0][1]].strip() if anchors else text.strip()
    for idx, (name, _start, end) in enumerate(anchors):
        stop = anchors[idx + 1][1] if idx + 1 < len(anchors) else len(text)
        body = _cap(text[end:stop].strip())
        out[name] = f"{out[name]}\n\n{body}".strip() if out[name] else body
    return out
