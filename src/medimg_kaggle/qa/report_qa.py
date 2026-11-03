"""common_report_qa: rule-based QA of de-identified Spanish radiology report text.

Checks (no network/LLM calls unless an ``llm_hook`` callable is explicitly
passed - disabled by default):
  - laterality mismatch between the order and the report text, or both
    "derecho/derecha" and "izquierdo/izquierda" mentioned without clarity.
  - critical-finding keywords (e.g. neumotorax, hemorragia intracraneal, TEP,
    diseccion aortica) that are not accompanied by a documented notification
    phrase (e.g. "se comunico", "notificado").
  - clinical question terms from the order missing from the conclusion.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from typing import Any

LATERALITY_TERMS: dict[str, str] = {
    "derecho": "right",
    "derecha": "right",
    "izquierdo": "left",
    "izquierda": "left",
}

CRITICAL_KEYWORDS: list[str] = [
    "neumotorax",
    "hemorragia intracraneal",
    "hemorragia subaracnoidea",
    "tep",
    "tromboembolismo pulmonar",
    "embolia pulmonar",
    "diseccion aortica",
]

NOTIFICATION_PHRASES: list[str] = [
    "se comunico",
    "se notifico",
    "notificado",
    "comunicado a",
    "se informo telefonicamente",
]


def _normalize(text: str) -> str:
    """Lowercase and strip accents so 'neumotórax' matches 'neumotorax'."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def run(
    report_text: str,
    order: dict[str, Any] | None = None,
    conclusion_text: str | None = None,
    llm_hook: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    if llm_hook is not None:
        raise NotImplementedError(
            "llm_hook is accepted for future use but not implemented yet; "
            "only the rule-based checks run today (pass llm_hook=None)."
        )

    order = order or {}
    text_norm = _normalize(report_text)
    issues: list[str] = []

    found_sides = {side for term, side in LATERALITY_TERMS.items() if re.search(rf"\b{term}s?\b", text_norm)}
    if len(found_sides) > 1:
        issues.append("report mentions both 'derecho/a' and 'izquierdo/a'; verify the correct side")
    expected_laterality = order.get("laterality")
    if expected_laterality:
        expected_norm = _normalize(expected_laterality)
        expected_side = LATERALITY_TERMS.get(expected_norm) or {"r": "right", "l": "left", "right": "right", "left": "left"}.get(expected_norm)
        if expected_side and found_sides and expected_side not in found_sides:
            issues.append(
                f"laterality mismatch: order says {expected_laterality!r} but report mentions {sorted(found_sides)}"
            )

    for keyword in CRITICAL_KEYWORDS:
        neg = r"(?:sin|no se (?:observa|observan|evidencia|evidencian|identifica|identifican)|no hay|descarta(?:da|do)?|ausencia de|negativo para)"
        present = [m for m in re.finditer(rf"\b{re.escape(keyword)}\b", text_norm)
                   if not re.search(rf"\b{neg}\b[^.;]{{0,40}}$", text_norm[: m.start()])]
        if present:
            notified = any(
                re.search(rf"(?<!no )\b{re.escape(phrase)}\b", text_norm) for phrase in NOTIFICATION_PHRASES
            )
            if not notified:
                issues.append(
                    f"critical finding keyword '{keyword}' found without a documented notification phrase"
                )
            break  # one issue is enough even if several critical keywords match

    clinical_question = order.get("clinical_question")
    if clinical_question:
        target_norm = _normalize(conclusion_text if conclusion_text is not None else report_text)
        terms = [w for w in re.findall(r"\w+", _normalize(clinical_question)) if len(w) > 3]
        missing = [w for w in terms if w not in target_norm]
        if missing:
            issues.append(f"conclusion may not address the clinical question terms: {missing}")

    return {"issues": issues}
