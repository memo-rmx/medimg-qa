"""CLI: ``python -m medimg_qa.dictation audio.mp3 --out informe.json``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import build_draft
from .asr import API_KEY_ENV, DEFAULT_MODEL, FALLBACK_MODEL, ASRError, ScribeClient


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m medimg_qa.dictation",
        description="Dictado radiológico en español con ElevenLabs Scribe -> borrador JSON estructurado.",
    )
    p.add_argument("audio", type=Path, help="archivo de audio (mp3, wav, m4a, ...)")
    p.add_argument("--out", type=Path, help="ruta del JSON de salida (por defecto, stdout)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"modelo de Scribe (por defecto {DEFAULT_MODEL})")
    p.add_argument("--fallback-model", default=FALLBACK_MODEL, help="modelo de respaldo ('' para desactivar)")
    p.add_argument("--language", default="es", help="language_code (por defecto es)")
    p.add_argument("--keyterms", type=Path, help="YAML de keyterms (por defecto keyterms_es.yaml del paquete)")
    p.add_argument(
        "--transcript",
        type=Path,
        help="usar una transcripción de texto ya hecha en vez de llamar a la API (útil para pruebas)",
    )
    args = p.parse_args(argv)

    try:
        if args.transcript:
            transcript = args.transcript.read_text(encoding="utf-8")
            model_id = None
        else:
            if not args.audio.is_file():
                p.error(f"no existe el archivo de audio: {args.audio}")
            client = ScribeClient(
                model_id=args.model,
                fallback_model_id=args.fallback_model or None,
                language_code=args.language,
                keyterms_path=args.keyterms,
            )
            result = client.transcribe(args.audio)
            transcript, model_id = result.text, result.model_id
    except ASRError as e:
        print(f"error: {e}", file=sys.stderr)
        if API_KEY_ENV in str(e):
            return 2
        return 1

    draft = build_draft(transcript, model_id=model_id, language_code=args.language)
    out = draft.to_json()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(out + "\n", encoding="utf-8")
        print(f"borrador escrito en {args.out} (requiere validación y firma del radiólogo)", file=sys.stderr)
    else:
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
