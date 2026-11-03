"""Cliente mínimo de ElevenLabs Scribe (``POST /v1/speech-to-text``).

- La API key se lee de la variable de entorno ``ELEVENLABS_API_KEY`` (nunca
  se guarda en el repo).
- ``language_code='es'`` por defecto.
- Modelo configurable: ``scribe_v2`` por defecto y ``scribe_v1`` como respaldo
  si la API rechaza el modelo principal (HTTP 400/404/422).
- ``keyterms``: lista de términos de radiología desde ``keyterms_es.yaml``.

Solo usa la biblioteca estándar; el transporte HTTP es inyectable para que las
pruebas no hagan llamadas de red.
"""

from __future__ import annotations

import json
import mimetypes
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib import error as urlerror
from urllib import request as urlrequest

import yaml

API_URL = "https://api.elevenlabs.io/v1/speech-to-text"
API_KEY_ENV = "ELEVENLABS_API_KEY"
DEFAULT_MODEL = "scribe_v2"
FALLBACK_MODEL = "scribe_v1"
DEFAULT_KEYTERMS_PATH = Path(__file__).with_name("keyterms_es.yaml")

# Modelos a los que se envía `keyterms`. Por precaución no se envía al modelo
# de respaldo scribe_v1; ajústalo si la documentación de ElevenLabs lo admite.
KEYTERM_MODELS = frozenset({"scribe_v2"})

MAX_KEYTERMS = 100
MAX_KEYTERM_CHARS = 50
MAX_KEYTERM_WORDS = 5
FALLBACK_STATUS = frozenset({400, 404, 422})


class ASRError(RuntimeError):
    """Error de la API de transcripción."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


# Firma del transporte: (url, headers, body) -> (status, body_bytes)
Transport = Callable[[str, dict[str, str], bytes], tuple[int, bytes]]


def load_keyterms(path: str | os.PathLike[str] | None = None) -> list[str]:
    """Carga y valida los términos clave del YAML (clave ``keyterms``)."""
    p = Path(path) if path else DEFAULT_KEYTERMS_PATH
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    terms = data.get("keyterms") if isinstance(data, dict) else data
    if not isinstance(terms, list):
        raise ValueError(f"{p}: se esperaba una lista en 'keyterms'")
    out: list[str] = []
    seen: set[str] = set()
    for t in terms:
        t = str(t).strip()
        if not t or t.lower() in seen:
            continue
        if len(t) > MAX_KEYTERM_CHARS or len(t.split()) > MAX_KEYTERM_WORDS:
            raise ValueError(
                f"keyterm demasiado largo (máx. {MAX_KEYTERM_CHARS} caracteres y {MAX_KEYTERM_WORDS} palabras): {t!r}"
            )
        seen.add(t.lower())
        out.append(t)
    if len(out) > MAX_KEYTERMS:
        raise ValueError(f"demasiados keyterms: {len(out)} (máx. {MAX_KEYTERMS})")
    return out


def _encode_multipart(fields: list[tuple[str, str]], file_field: str, filename: str, content: bytes) -> tuple[bytes, str]:
    boundary = f"----medimgqa{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for name, value in fields:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode("utf-8")
        )
    ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode("utf-8")
        + content
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def urllib_transport(url: str, headers: dict[str, str], body: bytes, timeout: float = 300.0) -> tuple[int, bytes]:
    req = urlrequest.Request(url, data=body, headers=headers, method="POST")
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (URL fija https)
            return resp.status, resp.read()
    except urlerror.HTTPError as e:
        return e.code, e.read()


@dataclass
class Transcription:
    text: str
    model_id: str
    language_code: str | None
    raw: dict[str, Any] = field(default_factory=dict)


class ScribeClient:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        model_id: str = DEFAULT_MODEL,
        fallback_model_id: str | None = FALLBACK_MODEL,
        language_code: str = "es",
        keyterms: list[str] | None = None,
        keyterms_path: str | os.PathLike[str] | None = None,
        url: str = API_URL,
        transport: Transport | None = None,
    ):
        self.api_key = api_key or os.environ.get(API_KEY_ENV)
        if not self.api_key:
            raise ASRError(f"falta la API key: define la variable de entorno {API_KEY_ENV}")
        self.model_id = model_id
        self.fallback_model_id = fallback_model_id
        self.language_code = language_code
        self.keyterms = keyterms if keyterms is not None else load_keyterms(keyterms_path)
        self.url = url
        self.transport = transport or urllib_transport

    def _fields(self, model_id: str) -> list[tuple[str, str]]:
        fields = [("model_id", model_id), ("language_code", self.language_code)]
        if model_id in KEYTERM_MODELS:
            fields += [("keyterms", t) for t in self.keyterms]
        return fields

    def _post(self, model_id: str, filename: str, content: bytes) -> dict[str, Any]:
        body, ctype = _encode_multipart(self._fields(model_id), "file", filename, content)
        headers = {"xi-api-key": self.api_key, "Content-Type": ctype, "Accept": "application/json"}
        status, data = self.transport(self.url, headers, body)
        if status >= 400:
            detail = data[:500].decode("utf-8", "replace")
            raise ASRError(f"ElevenLabs respondió HTTP {status} con modelo {model_id}: {detail}", status=status)
        try:
            return json.loads(data)
        except json.JSONDecodeError as e:
            raise ASRError(f"respuesta no JSON de ElevenLabs: {e}") from e

    def transcribe(self, audio_path: str | os.PathLike[str]) -> Transcription:
        p = Path(audio_path)
        content = p.read_bytes()
        model = self.model_id
        try:
            raw = self._post(model, p.name, content)
        except ASRError as e:
            if not self.fallback_model_id or self.fallback_model_id == model or e.status not in FALLBACK_STATUS:
                raise
            model = self.fallback_model_id
            raw = self._post(model, p.name, content)
        return Transcription(
            text=str(raw.get("text", "")), model_id=model, language_code=raw.get("language_code"), raw=raw
        )
