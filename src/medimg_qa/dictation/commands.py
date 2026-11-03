"""Comandos de dictado y números dictados -> texto con puntuación.

Determinístico: solo reglas, sin modelos. Reglas principales:

- ``punto`` / ``punto y seguido`` -> ``.``; ``coma`` -> ``,``; ``dos puntos``
  -> ``:``; ``punto y coma`` -> ``;``; ``punto y aparte`` -> ``.`` + párrafo;
  ``nuevo párrafo`` -> párrafo; ``nueva línea`` -> salto de línea;
  ``abrir/cerrar paréntesis`` -> ``(`` / ``)``.
- Números en palabras -> dígitos (``veintitrés`` -> ``23``). ``X coma Y`` con
  números a ambos lados -> decimal con coma (``cuatro coma dos`` -> ``4,2``).
- ``un``/``una``/``uno`` aislados no se convierten (``un nódulo`` queda igual),
  salvo como parte de un decimal (``uno coma cinco`` -> ``1,5``).
- Los comandos de puntuación reemplazan la puntuación que el ASR haya puesto
  justo al lado, para no duplicarla.
- Mayúscula al inicio, tras ``.`` y tras cada párrafo.
"""

from __future__ import annotations

import re
import unicodedata

PARAGRAPH = "\n\n"
LINE = "\n"

# Comandos (normalizados sin tildes, en minúsculas). Los más largos primero.
_COMMANDS: list[tuple[tuple[str, ...], str]] = sorted(
    [
        (("punto", "y", "aparte"), "." + PARAGRAPH),
        (("punto", "aparte"), "." + PARAGRAPH),
        (("punto", "y", "seguido"), "."),
        (("punto", "seguido"), "."),
        (("punto", "y", "coma"), ";"),
        (("nuevo", "parrafo"), PARAGRAPH),
        (("nueva", "linea"), LINE),
        (("dos", "puntos"), ":"),
        (("abrir", "parentesis"), "("),
        (("cerrar", "parentesis"), ")"),
        (("punto",), "."),
        (("coma",), ","),
    ],
    key=lambda c: -len(c[0]),
)

_UNITS = {
    "cero": 0, "uno": 1, "un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
    "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16, "diecisiete": 17,
    "dieciocho": 18, "diecinueve": 19, "veinte": 20, "veintiuno": 21, "veintiun": 21,
    "veintiuna": 21, "veintidos": 22, "veintitres": 23, "veinticuatro": 24,
    "veinticinco": 25, "veintiseis": 26, "veintisiete": 27, "veintiocho": 28,
    "veintinueve": 29,
}
_TENS = {"treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90}
_HUNDREDS = {
    "cien": 100, "ciento": 100, "doscientos": 200, "doscientas": 200, "trescientos": 300,
    "trescientas": 300, "cuatrocientos": 400, "cuatrocientas": 400, "quinientos": 500,
    "quinientas": 500, "seiscientos": 600, "seiscientas": 600, "setecientos": 700,
    "setecientas": 700, "ochocientos": 800, "ochocientas": 800, "novecientos": 900,
    "novecientas": 900,
}
_AMBIGUOUS = {"un", "una", "uno"}
_NO_SPACE_BEFORE = {".", ",", ":", ";", ")"}
_SENTENCE_PUNCT = {".", ",", ":", ";"}

_TOKEN_RE = re.compile(r"\n+|\d+(?:[.,]\d+)*|[^\W\d_]+(?:-[^\W\d_]+)*|[^\w\s]", re.UNICODE)


def _norm(word: str) -> str:
    nfkd = unicodedata.normalize("NFKD", word.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _is_num_word(n: str) -> bool:
    return n in _UNITS or n in _TENS or n in _HUNDREDS or n == "mil"


def _match_command(norms: list[str], i: int) -> tuple[int, str] | None:
    for words, out in _COMMANDS:
        if tuple(norms[i : i + len(words)]) == words:
            return len(words), out
    return None


def _starts_multiword_command(norms: list[str], i: int) -> bool:
    m = _match_command(norms, i)
    return bool(m and m[0] > 1)


def _parse_int(norms: list[str], i: int) -> tuple[int, int] | None:
    """Parsea un entero en palabras desde ``i``. Devuelve (valor, tokens consumidos)."""
    total = 0
    current = 0
    j = i
    last = None  # None | "units" | "tens" | "hundreds" | "mil"
    while j < len(norms):
        n = norms[j]
        if _starts_multiword_command(norms, j):  # p. ej. "dos puntos"
            break
        if n == "cero":
            if last is None:
                j += 1  # "cero" no se combina con nada más
            break
        if n in _HUNDREDS and last in (None, "mil"):
            current += _HUNDREDS[n]
            last = "hundreds"
        elif n in _TENS and last in (None, "mil", "hundreds"):
            current += _TENS[n]
            last = "tens"
            # "treinta y dos"
            if (
                j + 2 < len(norms)
                and norms[j + 1] == "y"
                and 1 <= _UNITS.get(norms[j + 2], 0) <= 9
                and not _starts_multiword_command(norms, j + 2)
            ):
                current += _UNITS[norms[j + 2]]
                last = "units"
                j += 2
        elif n in _UNITS and last in (None, "mil", "hundreds"):
            current += _UNITS[n]
            last = "units"
        elif n == "mil" and last != "mil" and total == 0:
            total = (current or 1) * 1000
            current = 0
            last = "mil"
        else:
            break
        j += 1
    if j == i:
        return None
    return total + current, j - i


_DIGIT_WORDS = {k: v for k, v in _UNITS.items() if v <= 9 and k not in {"un", "una"}}


def _parse_fraction(norms: list[str], i: int) -> tuple[str, int] | None:
    """Parte decimal: dígitos sueltos ("cero cinco" -> "05") o un entero ("veinticinco")."""
    if i >= len(norms) or norms[i] in {"un", "una"}:
        return None
    if norms[i] == "cero":
        digits = ""
        j = i
        while j < len(norms) and norms[j] in _DIGIT_WORDS and not _starts_multiword_command(norms, j):
            digits += str(_DIGIT_WORDS[norms[j]])
            j += 1
        return digits, j - i
    parsed = _parse_int(norms, i)
    if parsed is None:
        return None
    return str(parsed[0]), parsed[1]


def _convert(tokens: list[str]) -> list[tuple[str, str]]:
    """Devuelve una lista de (tipo, texto) con tipo en word|punct|break."""
    norms = [_norm(t) for t in tokens]
    out: list[tuple[str, str]] = []

    def emit_punct(p: str) -> None:
        # Un comando de puntuación reemplaza la puntuación del ASR (o de otro
        # comando) inmediatamente anterior; los saltos de párrafo no.
        if p not in (PARAGRAPH, LINE):
            while out and out[-1][0] == "punct" and out[-1][1] in _SENTENCE_PUNCT:
                out.pop()
        if p.startswith("."):
            out.append(("punct", "."))
            p = p[1:]
            if not p:
                return
        if p in (PARAGRAPH, LINE):
            out.append(("break", p))
        else:
            out.append(("punct", p))

    i = 0
    last_was_command = False
    while i < len(tokens):
        tok, n = tokens[i], norms[i]
        if tok.startswith("\n"):
            out.append(("break", PARAGRAPH if len(tok) > 1 else LINE))
            i += 1
            continue
        # Puntuación del ASR justo después de un comando: se descarta.
        if last_was_command and n in _SENTENCE_PUNCT:
            i += 1
            continue
        last_was_command = False
        # Números (antes que comandos, para capturar "cuatro coma dos"),
        # pero "dos puntos" se trata como comando.
        cmd = _match_command(norms, i)
        if _is_num_word(n) and not (cmd and cmd[0] > 1):
            parsed = _parse_int(norms, i)
            if parsed:
                value, used = parsed
                k = i + used
                if k + 1 < len(norms) and norms[k] == "coma":
                    frac = _parse_fraction(norms, k + 1)
                    if frac and frac[0]:
                        out.append(("word", f"{value},{frac[0]}"))
                        i = k + 1 + frac[1]
                        continue
                if used == 1 and n in _AMBIGUOUS:
                    out.append(("word", tok))
                    i += 1
                    continue
                out.append(("word", str(value)))
                i = k
                continue
        if cmd:
            emit_punct(cmd[1])
            i += cmd[0]
            last_was_command = True
            continue
        if n in _NO_SPACE_BEFORE or n == "(":
            out.append(("punct", tok))
        else:
            out.append(("word", tok))
        i += 1
    return out


def _render(items: list[tuple[str, str]]) -> str:
    parts: list[str] = []
    capitalize = True
    prev = None  # tipo del item anterior
    prev_text = ""
    for kind, text in items:
        if kind == "break":
            # Normaliza saltos: no más de un párrafo seguido.
            while parts and parts[-1] in (" ",):
                parts.pop()
            if parts and parts[-1] in (PARAGRAPH, LINE):
                if text == PARAGRAPH:
                    parts[-1] = PARAGRAPH
            elif parts:
                parts.append(text)
            capitalize = True
            prev, prev_text = kind, text
            continue
        if kind == "punct":
            if text in _NO_SPACE_BEFORE:
                if prev == "break" or not parts:
                    prev, prev_text = kind, text
                    continue  # puntuación al inicio de párrafo: se descarta
                parts.append(text)
            else:  # "("
                if parts and prev != "break":
                    parts.append(" ")
                parts.append(text)
            if text == ".":
                capitalize = True
            prev, prev_text = kind, text
            continue
        # word
        if parts and prev != "break" and not (prev == "punct" and prev_text == "("):
            parts.append(" ")
        if capitalize and text[:1].isalpha():
            text = text[:1].upper() + text[1:]
        if text[:1].isalnum():
            capitalize = False
        parts.append(text)
        prev, prev_text = kind, text
    return "".join(parts).strip()


def apply_commands(text: str) -> str:
    """Aplica comandos de dictado y convierte números dictados a dígitos."""
    text = text.replace("\r\n", "\n")
    tokens = _TOKEN_RE.findall(text)
    return _render(_convert(tokens))
