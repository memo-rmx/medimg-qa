"""Pruebas del módulo de dictado. Sin red: la API de ElevenLabs se simula.

El fixture es un dictado INVENTADO de una radiografía de tórax; no contiene
datos de pacientes reales.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from medimg_qa.dictation import DISCLAIMER, ReportDraft, apply_commands, build_draft, structure_report
from medimg_qa.dictation import asr
from medimg_qa.dictation.__main__ import main

FIXTURE = Path(__file__).parent / "fixtures" / "dictation" / "rx_torax_sintetico.txt"


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("llamada de red no permitida en pruebas")

    monkeypatch.setattr(asr, "urllib_transport", boom)
    monkeypatch.setattr(asr.urlrequest, "urlopen", boom)


@pytest.fixture
def dictation() -> str:
    return FIXTURE.read_text(encoding="utf-8")


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[tuple[str, dict, bytes]] = []

    def __call__(self, url, headers, body):
        self.calls.append((url, headers, body))
        return self.responses.pop(0)


def _ok(text, model="scribe_v2"):
    return 200, json.dumps({"text": text, "language_code": "spa", "language_probability": 0.99, "words": []}).encode()


# --- commands -----------------------------------------------------------------


@pytest.mark.parametrize(
    "dictado, esperado",
    [
        ("pulmones claros punto", "Pulmones claros."),
        ("sin derrame coma sin neumotórax punto", "Sin derrame, sin neumotórax."),
        ("indicación dos puntos tos", "Indicación: tos"),
        ("normal punto y aparte sigue", "Normal.\n\nSigue"),
        ("normal nuevo párrafo sigue", "Normal\n\nSigue"),
        ("normal punto nuevo parrafo sigue", "Normal.\n\nSigue"),
        ("nódulo de cuatro coma dos centímetros punto", "Nódulo de 4,2 centímetros."),
        ("índice de cero coma cuarenta y cinco", "Índice de 0,45"),
        ("mide cero coma cero cinco mm", "Mide 0,05 mm"),
        ("treinta y dos coma cinco", "32,5"),
        ("ciento veinte coma veinticinco", "120,25"),
        ("mil novecientos noventa y nueve", "1999"),
        ("uno coma cinco cm y un nódulo", "1,5 cm y un nódulo"),
        ("dos nódulos coma tres quistes", "2 nódulos, 3 quistes"),
        ("tos dos puntos seca", "Tos: seca"),
        ("abrir paréntesis ver previo cerrar paréntesis punto", "(Ver previo)."),
        # Puntuación del ASR junto a un comando no se duplica.
        ("Pulmones claros. Punto. Nuevo párrafo. Sin derrame.", "Pulmones claros.\n\nSin derrame."),
        ("Normal, coma, sigue", "Normal, sigue"),
    ],
)
def test_apply_commands(dictado, esperado):
    assert apply_commands(dictado) == esperado


def test_apply_commands_is_deterministic(dictation):
    outs = {apply_commands(dictation) for _ in range(5)}
    assert len(outs) == 1


# --- structurer ---------------------------------------------------------------


def test_structure_full_fixture(dictation):
    s = structure_report(apply_commands(dictation))
    assert s["indicacion"] == "Tos y fiebre de 5 días de evolución."
    assert s["tecnica"].startswith("Radiografía de tórax en proyección posteroanterior")
    assert "4,2 centímetros" in s["hallazgos"]
    assert "0,45" in s["hallazgos"]
    assert "neumonía" in s["impresion"]
    assert s["recomendacion"] == "Control radiográfico en 6 semanas."
    assert s["sin_seccion"] == ""


def test_structure_heading_inside_sentence_is_not_anchor():
    s = structure_report("Hallazgos: la técnica fue adecuada. Impresión: normal.")
    assert s["tecnica"] == ""
    assert s["hallazgos"] == "La técnica fue adecuada."
    assert s["impresion"] == "Normal."


def test_structure_without_headings_and_accentless():
    assert structure_report("Texto libre.")["sin_seccion"] == "Texto libre."
    s = structure_report("Preámbulo.\nIMPRESION: sin hallazgos agudos.\nRecomendaciones: ninguna.")
    assert s["sin_seccion"] == "Preámbulo."
    assert s["impresion"] == "Sin hallazgos agudos."
    assert s["recomendacion"] == "Ninguna."


# --- schema -------------------------------------------------------------------


def test_draft_is_always_draft_with_disclaimer():
    d = ReportDraft(draft=False, aviso="otro")  # type: ignore[arg-type]
    assert d.draft is True and d.requiere_firma_radiologo is True
    assert d.aviso == DISCLAIMER
    assert "firma del radiólogo" in DISCLAIMER


def test_build_draft_json(dictation):
    d = build_draft(dictation, model_id="scribe_v2")
    data = json.loads(d.to_json())
    for k in ("indicacion", "tecnica", "hallazgos", "impresion", "recomendacion", "draft", "aviso"):
        assert k in data
    assert data["draft"] is True
    assert data["modelo_asr"] == "scribe_v2"
    assert data["advertencias"] == []
    assert build_draft("solo texto").advertencias  # faltan hallazgos/impresión


# --- asr ----------------------------------------------------------------------


def test_keyterms_yaml_valid():
    terms = asr.load_keyterms()
    assert "neumotórax" in terms and "Hallazgos" in terms
    assert len(terms) <= asr.MAX_KEYTERMS


def test_keyterms_validation(tmp_path):
    p = tmp_path / "k.yaml"
    p.write_text("keyterms:\n  - " + "x" * 60 + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        asr.load_keyterms(p)


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv(asr.API_KEY_ENV, raising=False)
    with pytest.raises(asr.ASRError, match=asr.API_KEY_ENV):
        asr.ScribeClient()


def test_transcribe_request_shape(tmp_path, monkeypatch):
    monkeypatch.setenv(asr.API_KEY_ENV, "clave-falsa")
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"ID3fake")
    t = FakeTransport([_ok("hallazgos dos puntos normal punto")])
    r = asr.ScribeClient(transport=t, keyterms=["neumotórax", "derrame pleural"]).transcribe(audio)
    assert r.text.startswith("hallazgos") and r.model_id == "scribe_v2"
    url, headers, body = t.calls[0]
    assert url == "https://api.elevenlabs.io/v1/speech-to-text"
    assert headers["xi-api-key"] == "clave-falsa"
    text = body.decode("utf-8", "replace")
    assert 'name="model_id"\r\n\r\nscribe_v2' in text
    assert 'name="language_code"\r\n\r\nes' in text
    assert text.count('name="keyterms"') == 2 and "neumotórax" in text
    assert 'name="file"; filename="audio.mp3"' in text and "ID3fake" in text


def test_transcribe_falls_back_to_v1(tmp_path, monkeypatch):
    monkeypatch.setenv(asr.API_KEY_ENV, "clave-falsa")
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    t = FakeTransport([(422, b'{"detail":"invalid model"}'), _ok("texto")])
    r = asr.ScribeClient(transport=t, keyterms=["neumotórax"]).transcribe(audio)
    assert r.model_id == "scribe_v1"
    second = t.calls[1][2].decode("utf-8", "replace")
    assert 'name="model_id"\r\n\r\nscribe_v1' in second
    assert 'name="keyterms"' not in second


def test_transcribe_no_fallback_on_auth_error(tmp_path, monkeypatch):
    monkeypatch.setenv(asr.API_KEY_ENV, "clave-falsa")
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    t = FakeTransport([(401, b"unauthorized")])
    with pytest.raises(asr.ASRError) as e:
        asr.ScribeClient(transport=t, keyterms=[]).transcribe(audio)
    assert e.value.status == 401 and len(t.calls) == 1


# --- CLI ----------------------------------------------------------------------


def test_cli_end_to_end_mocked(tmp_path, monkeypatch, dictation):
    monkeypatch.setenv(asr.API_KEY_ENV, "clave-falsa")
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"ID3fake")
    t = FakeTransport([_ok(dictation)])
    monkeypatch.setattr(asr, "urllib_transport", t)
    out = tmp_path / "informe.json"
    assert main([str(audio), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["draft"] is True
    assert "neumonía" in data["impresion"]
    assert data["modelo_asr"] == "scribe_v2"


def test_cli_missing_key(tmp_path, monkeypatch):
    monkeypatch.delenv(asr.API_KEY_ENV, raising=False)
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"x")
    assert main([str(audio), "--out", str(tmp_path / "o.json")]) == 2


def test_cli_with_transcript(tmp_path, capsys):
    assert main([str(tmp_path / "no-usado.mp3"), "--transcript", str(FIXTURE)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["recomendacion"] == "Control radiográfico en 6 semanas."
