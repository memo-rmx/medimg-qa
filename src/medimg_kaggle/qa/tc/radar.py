"""tc_radar_findings: RADAR (Alibaba DAMO Academy), VLM para TC abdominal con contraste.

RADAR (Zhang et al., *Science* 2026, doi:10.1126/science.aec6129) puntúa 146
hallazgos en 18 órganos de un TC abdominal con contraste. Código y pesos están
bajo **CC BY-NC-SA 4.0** y, según upstream, son "for research purposes only":
**no apto para uso clínico**.

Reglas de este wrapper:

- **Licencia (solo informativa)**: el modelo ``radar`` del catálogo es
  ``non_commercial`` (CC BY-NC-SA 4.0) y ``research_only``. Por decisión del
  responsable (2026-11-04) las licencias no bloquean: el módulo corre sin
  opt-in, ``license_audit.ensure_model_allowed`` solo registra un aviso en el
  log y la salida lleva ``license_notices``. Las antiguas opciones
  ``enable_models``/``allow_non_commercial``/``allow_gated`` se aceptan y se
  ignoran. ``clinical_use_warning`` ("No apto para uso clínico") y
  ``research_only`` se mantienen como información.
- **Pesos solo en Kaggle**: el backend real se niega a ejecutarse fuera de un
  kernel de Kaggle; clona el código upstream (commit fijado), instala sus
  dependencias y descarga los pesos de Hugging Face en ``/kaggle/working``. Nada
  se descarga en el repositorio ni en la máquina local.
- **Sin PHI ni rutas**: el volumen se pasa a upstream con un nombre neutro
  (``case.nii.gz``); la salida no contiene rutas ni nombres de archivo; los
  errores no citan rutas.

Salida (``tc_radar_findings.json``): puntuación por hallazgo (``score``, sin
calibrar), ``flagged`` si ``score >= threshold`` y, por órgano, si upstream lo
evaluó (RADAR solo puntúa órganos completos dentro del campo de visión).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

from . import _ct
from .radar_vocab import FINDINGS, LABEL_TO_ID, ORGANS

MODEL_ID = "radar"
MODULE_ID = "tc_radar_findings"
UPSTREAM_REPO = "https://github.com/alibaba-damo-academy/damo-radar"
#: Commit upstream verificado (README, INFERENCE.md, inference_demo.py).
UPSTREAM_COMMIT = "0dbf0ece209b77d722588e5e7943014d3db48f7f"
#: Repo de Hugging Face usado por ``download_scripts/download_checkpoints.py``
#: upstream; configurable con ``hf_repo=`` / ``MEDIMG_RADAR_HF_REPO``.
DEFAULT_HF_REPO = "radar-generalist/RADAR"
CHECKPOINT_NAME = "checkpoint_radar_pretrain.pth"
LICENSE = "CC BY-NC-SA 4.0"
CLINICAL_WARNING = (
    "No apto para uso clínico: RADAR es un modelo de investigación (CC BY-NC-SA 4.0, "
    "solo uso no comercial); requiere revisión de un radiólogo."
)
CONTRAST_CAVEAT = (
    "Entrenado con TC abdominal con contraste; en TC sin contraste o de otra región "
    "las puntuaciones no son fiables."
)
DEFAULT_THRESHOLD = 0.5
KAGGLE_WORK = Path("/kaggle/working")

_PAREN_RE = re.compile(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*$")


class RadarError(RuntimeError):
    """RADAR no se puede ejecutar (fuera de Kaggle, salida upstream inválida, ...)."""


# ------------------------------------------------------------------ entorno
def in_kaggle() -> bool:
    """True dentro de un kernel de Kaggle (único sitio donde se descargan pesos)."""
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or KAGGLE_WORK.is_dir()


#: Opciones de opt-in de licencia antiguas: se aceptan y se ignoran.
_LEGACY_LICENSE_OPTS = ("allow_non_commercial", "allow_gated", "enable_models")


# ------------------------------------------------------------------ parseo del CSV upstream
def parse_scores(csv_text: str) -> dict[str, float | None]:
    """CSV de ``inference_demo.py`` (una fila) -> ``{finding_id: score|None}``.

    Las columnas son ``file_name`` y ``<etiqueta zh> (<Órgano>_<Hallazgo>)``;
    una celda vacía significa que el órgano no se evaluó.
    """
    rows = list(csv.reader(csv_text.lstrip("﻿").splitlines()))
    if len(rows) < 2:
        raise RadarError("RADAR output CSV has no result row")
    header, row = rows[0], rows[1]
    scores: dict[str, float | None] = {}
    for name, cell in zip(header[1:], row[1:]):
        match = _PAREN_RE.search(name)
        fid = LABEL_TO_ID.get(match.group(1).strip()) if match else None
        if fid is None:
            continue  # columna desconocida: se ignora (no se exporta texto libre de upstream)
        cell = cell.strip()
        if cell == "":
            scores[fid] = None
            continue
        try:
            value = float(cell)
        except ValueError as exc:
            raise RadarError("RADAR output CSV has a non-numeric score") from exc
        if not 0.0 <= value <= 1.0:
            raise RadarError("RADAR output CSV has a score outside [0, 1]")
        scores[fid] = value
    missing = [f[0] for f in FINDINGS if f[0] not in scores]
    if len(missing) == len(FINDINGS):
        raise RadarError("RADAR output CSV has none of the expected finding columns")
    for fid in missing:
        scores[fid] = None
    return scores


def summarize(scores: Mapping[str, float | None], threshold: float = DEFAULT_THRESHOLD) -> dict[str, Any]:
    """Hallazgos y resumen por órgano a partir de ``{finding_id: score|None}``."""
    findings: list[dict[str, Any]] = []
    organs = {o: {"assessed": False, "n_scored": 0, "n_flagged": 0} for o in ORGANS}
    for fid, organ, label in FINDINGS:
        score = scores.get(fid)
        if score is None:
            continue
        flagged = float(score) >= threshold
        findings.append({"id": fid, "organ": organ, "finding": label,
                         "score": round(float(score), 4), "flagged": flagged})
        organs[organ]["assessed"] = True
        organs[organ]["n_scored"] += 1
        organs[organ]["n_flagged"] += int(flagged)
    findings.sort(key=lambda f: -f["score"])
    return {
        "findings": findings,
        "flagged": [f["id"] for f in findings if f["flagged"]],
        "organs": organs,
        "n_scored": len(findings),
        "n_flagged": sum(f["flagged"] for f in findings),
        "organs_not_assessed": [o for o, v in organs.items() if not v["assessed"]],
    }


# ------------------------------------------------------------------ backend real (solo Kaggle)
def _run_cmd(cmd: list[str], **kw: Any) -> None:
    subprocess.run(cmd, check=True, **kw)


def _sha256_16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


class KaggleRadarBackend:
    """Clona upstream, descarga pesos y ejecuta ``inference_demo.py``. Solo en Kaggle.

    ``runner`` (subprocess) y ``downloader`` (``huggingface_hub.snapshot_download``)
    se pueden inyectar en pruebas; nunca se ejecutan descargas reales en tests.
    """

    def __init__(
        self,
        work_dir: Path | str | None = None,
        hf_repo: str | None = None,
        hf_revision: str | None = None,
        runner: Callable[..., Any] | None = None,
        downloader: Callable[..., Any] | None = None,
        python: str | None = None,
        install_requirements: bool = True,
    ):
        self.work_dir = Path(work_dir) if work_dir else KAGGLE_WORK / "radar"
        self.hf_repo = hf_repo or os.environ.get("MEDIMG_RADAR_HF_REPO") or DEFAULT_HF_REPO
        self.hf_revision = hf_revision or os.environ.get("MEDIMG_RADAR_HF_REVISION") or None
        self._run = runner or _run_cmd
        self._download = downloader
        self.python = python or sys.executable
        self.install_requirements = install_requirements
        self.weights_id: str | None = None

    @property
    def code_dir(self) -> Path:
        return self.work_dir / "damo-radar"

    @property
    def ckpt_dir(self) -> Path:
        return self.code_dir / "ckpt"

    def prepare(self) -> None:
        if not in_kaggle():
            raise RadarError(
                "RADAR weights are only downloaded inside a Kaggle kernel; refusing to run locally"
            )
        self.work_dir.mkdir(parents=True, exist_ok=True)
        if not (self.code_dir / "RADAR_inference" / "inference_demo.py").exists():
            self._run(["git", "clone", "--quiet", UPSTREAM_REPO, str(self.code_dir)])
            self._run(["git", "-C", str(self.code_dir), "checkout", "--quiet", UPSTREAM_COMMIT])
            if self.install_requirements:
                self._run([self.python, "-m", "pip", "install", "-q", "-r",
                           str(self.code_dir / "requirements.txt")])
        ckpt = self.ckpt_dir / CHECKPOINT_NAME
        if not ckpt.exists():
            download = self._download
            if download is None:
                from huggingface_hub import snapshot_download as download  # pragma: no cover
            download(repo_id=self.hf_repo, repo_type="model", revision=self.hf_revision,
                     local_dir=str(self.ckpt_dir))
        if not ckpt.exists():
            raise RadarError("RADAR checkpoint missing after download")
        self.weights_id = f"radar:sha256-{_sha256_16(ckpt)}"

    def __call__(self, nifti_path: Path, work_dir: Path) -> str:
        self.prepare()
        img_dir = Path(work_dir) / "radar_in"
        out_dir = Path(work_dir) / "radar_out"
        shutil.rmtree(img_dir, ignore_errors=True)
        img_dir.mkdir(parents=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        # Nombre neutro: el CSV upstream lleva file_name y no debe citar el original.
        shutil.copyfile(nifti_path, img_dir / "case.nii.gz")
        env = dict(os.environ, MODEL_ROOT=str(self.ckpt_dir), CONFIGS_ROOT=str(self.ckpt_dir))
        self._run(
            [self.python, "inference_demo.py", "--img_dir", str(img_dir),
             "--save_dir", str(out_dir), "--save_tag", "case"],
            cwd=str(self.code_dir / "RADAR_inference"), env=env,
        )
        result = out_dir / "RADAR_infer_results_case.csv"
        if not result.exists():
            raise RadarError("RADAR produced no result CSV")
        return result.read_text(encoding="utf-8-sig")


# ------------------------------------------------------------------ módulo
def run(study_path: Path | str, output_dir: Path | str | None = None, **opts: Any) -> dict[str, Any]:
    """Ejecuta RADAR sobre un TC abdominal con contraste (NIfTI o carpeta DICOM).

    Opciones: ``threshold`` (0.5), ``predict`` (callable ``(nifti, work_dir) ->
    csv_text``, para pruebas), ``backend`` (instancia tipo
    :class:`KaggleRadarBackend`) y ``hf_repo``/``hf_revision``. Las opciones de
    licencia antiguas (``enable_models``/``allow_non_commercial``/``allow_gated``)
    se ignoran: la licencia solo se registra (``license_notices``), nunca bloquea.
    """
    from ..license_audit import ensure_model_allowed

    for key in _LEGACY_LICENSE_OPTS:
        opts.pop(key, None)
    # Registro informativo de la licencia (aviso en el log); nunca lanza.
    license_info = ensure_model_allowed(MODEL_ID)
    license_notices = [str(n) for n in license_info.get("license_notices") or []]

    output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="tc_radar_"))
    output_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(opts.get("threshold", DEFAULT_THRESHOLD))
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be in (0, 1)")

    predict = opts.get("predict")
    backend = opts.get("backend")
    if predict is None:
        backend = backend or KaggleRadarBackend(hf_repo=opts.get("hf_repo"), hf_revision=opts.get("hf_revision"))
        predict = backend

    ct_path = _ct.prepare_ct(study_path, output_dir)
    csv_text = predict(Path(ct_path), output_dir)
    scores = parse_scores(csv_text)
    summary = summarize(scores, threshold)

    weights = getattr(backend, "weights_id", None) if backend is not None else None
    result: dict[str, Any] = {
        "module": MODULE_ID,
        "model": MODEL_ID,
        "status": "ok" if summary["n_scored"] else "not_assessable",
        "reason": None if summary["n_scored"] else "no organ was assessed (organs outside the field of view or not intact)",
        "weights": weights or ("predict-callable" if backend is None else "unknown"),
        "upstream": UPSTREAM_REPO,
        "upstream_commit": UPSTREAM_COMMIT,
        "license": LICENSE,
        "license_notices": license_notices,
        "research_only": True,
        "clinical_use_warning": CLINICAL_WARNING,
        "caveats": [CONTRAST_CAVEAT, "Puntuaciones sin calibrar: 'flagged' = score >= threshold."],
        "requires_radiologist_review": True,
        "validated": False,
        "threshold": threshold,
        **summary,
    }
    out = output_dir / "tc_radar_findings.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    result["output_path"] = str(out)
    return result
