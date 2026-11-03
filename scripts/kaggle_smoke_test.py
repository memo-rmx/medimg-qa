#!/usr/bin/env python
"""Smoke test de ``tc_organ_volumes`` y ``rx_chest`` en una GPU de Kaggle (T4).

Usa SOLO datos públicos de ejemplo, nunca datos de pacientes reales:

* TC: ``example_ct.nii.gz`` de los tests de TotalSegmentator (Apache-2.0),
  un TC de cuerpo entero remuestreado a 3 mm que proviene del dataset público
  TotalSegmentator (Zenodo, CC-BY-4.0).
* RX: ``00000001_000.png`` de los tests de TorchXRayVision (Apache-2.0),
  imagen del dataset público NIH ChestX-ray14 (CC0).

Ambos se descargan desde una revisión fija (commit) de GitHub y se verifican
con SHA-256. Los pesos se descargan desde los repositorios oficiales de
TotalSegmentator y TorchXRayVision.

Uso en Kaggle (celda de notebook o consola)::

    python scripts/kaggle_smoke_test.py                # instala, descarga y ejecuta todo
    python scripts/kaggle_smoke_test.py --skip-install # si ya instalaste dependencias
    python scripts/kaggle_smoke_test.py --via cli      # ejecuta vía `medimg-kaggle run-module`

Se puede importar desde el notebook (``notebooks/kaggle_smoke_test.ipynb``)
para ejecutar paso a paso. Herramienta de investigación: NO es un dispositivo
médico y sus resultados no deben usarse para decisiones clínicas.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

IN_KAGGLE = Path("/kaggle/working").is_dir()
DEFAULT_WORK_DIR = Path("/kaggle/working/smoke") if IN_KAGGLE else REPO_ROOT / "smoke_out"

#: Dependencias de inferencia (torch ya viene preinstalado en Kaggle).
PIP_PACKAGES = ["TotalSegmentator", "torchxrayvision", "pydicom", "nibabel", "pillow"]

_TS_COMMIT = "c59be95b839252dd993e1e32ff3369168d9f4eab"
_XRV_COMMIT = "17726dd8f5e756eec3e5ae958281a289b05b1dae"


@dataclass(frozen=True)
class Sample:
    """Un archivo de ejemplo público, con origen y licencia documentados."""

    key: str
    module: str
    filename: str
    url: str
    sha256: str
    source: str
    license: str


SAMPLES: dict[str, Sample] = {
    "ct": Sample(
        key="ct",
        module="tc_organ_volumes",
        filename="example_ct.nii.gz",
        url=f"https://raw.githubusercontent.com/wasserth/TotalSegmentator/{_TS_COMMIT}/tests/reference_files/example_ct.nii.gz",
        sha256="dbd3ae6d614d1d7ef3a46925c30c70038ed52da6b37fdd6afdc7b9b71387e3e1",
        source="TotalSegmentator tests/reference_files (dataset público TotalSegmentator, Zenodo)",
        license="Apache-2.0 (repo) / CC-BY-4.0 (dataset)",
    ),
    "cxr": Sample(
        key="cxr",
        module="rx_chest",
        filename="00000001_000.png",
        url=f"https://raw.githubusercontent.com/mlmed/torchxrayvision/{_XRV_COMMIT}/tests/00000001_000.png",
        sha256="c8cbe59e6b9b186060dc68e63965658fa6b5b3ada6648d25c189b8b69b43cd4c",
        source="TorchXRayVision tests (imagen pública NIH ChestX-ray14)",
        license="Apache-2.0 (repo) / CC0 (NIH ChestX-ray14)",
    ),
}

DEFAULT_XRV_WEIGHTS = "densenet121-res224-all"


# --------------------------------------------------------------------------- utilidades


def ensure_src_on_path() -> None:
    """Permite importar ``medimg_kaggle`` sin instalar el paquete."""
    if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))


def log(msg: str) -> None:
    print(f"[smoke] {msg}", flush=True)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, sha256: str | None = None, *, timeout: float = 120.0) -> Path:
    """Descarga ``url`` a ``dest`` (si no existe ya con el hash correcto) y verifica SHA-256."""
    dest = Path(dest)
    if dest.exists() and (sha256 is None or sha256_of(dest) == sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "medimg-kaggle-smoke-test"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    if sha256 is not None:
        got = sha256_of(tmp)
        if got != sha256:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 no coincide para {url}: esperado {sha256}, obtenido {got}")
    tmp.replace(dest)
    return dest


def download_samples(data_dir: Path, keys: list[str] | None = None) -> dict[str, Path]:
    """Descarga los ejemplos públicos (CT y RX) y devuelve ``{key: ruta}``."""
    paths: dict[str, Path] = {}
    for key in (list(SAMPLES) if keys is None else keys):
        sample = SAMPLES[key]
        log(f"descargando {sample.filename} ({sample.source})")
        paths[key] = download_file(sample.url, Path(data_dir) / sample.filename, sample.sha256)
    return paths


def install_dependencies(packages: list[str] | None = None, *, runner: Callable[..., Any] = subprocess.check_call) -> list[str]:
    """``pip install`` de dependencias + este repo en modo editable."""
    cmd = [sys.executable, "-m", "pip", "install", "-q", *(packages or PIP_PACKAGES)]
    if (REPO_ROOT / "pyproject.toml").exists():
        cmd += ["-e", str(REPO_ROOT)]
    log(" ".join(cmd))
    runner(cmd)
    return cmd


def gpu_info() -> dict[str, Any]:
    """Información de GPU vía torch (si está instalado). Nunca falla."""
    info: dict[str, Any] = {"torch": None, "cuda_available": False, "devices": []}
    try:
        import torch
    except ImportError:
        return info
    info["torch"] = getattr(torch, "__version__", "?")
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                info["devices"].append({"index": i, "name": props.name, "total_memory_gb": round(props.total_memory / 1024**3, 2)})
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def nvidia_smi() -> str:
    """Salida de ``nvidia-smi`` (o un aviso si no hay GPU)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "nvidia-smi no disponible (¿GPU desactivada en el notebook?)"
    try:
        return subprocess.run([exe], capture_output=True, text=True, timeout=30).stdout
    except Exception as exc:  # noqa: BLE001
        return f"nvidia-smi falló: {exc}"


def resolve_device(requested: str = "auto") -> str:
    """'auto' -> 'gpu' si hay CUDA, si no 'cpu'."""
    if requested in ("gpu", "cpu"):
        return requested
    return "gpu" if gpu_info()["cuda_available"] else "cpu"


def module_opts(module_id: str, device: str, *, fast: bool = True) -> dict[str, Any]:
    """Opciones por módulo. TotalSegmentator usa 'gpu'/'cpu'; torch usa 'cuda'/'cpu'."""
    if module_id == "tc_organ_volumes":
        return {"device": device, "fast": fast}
    if module_id == "rx_chest":
        return {"device": "cuda" if device == "gpu" else "cpu", "weights": DEFAULT_XRV_WEIGHTS}
    return {}


def download_weights(device: str = "cpu", *, fast: bool = True, modules: list[str] | None = None) -> dict[str, str]:
    """Pre-descarga los pesos de ambos modelos para separar el tiempo de descarga del de inferencia.

    Si falla, no es fatal: cada módulo vuelve a intentarlo en su primera ejecución.
    """
    status: dict[str, str] = {}
    modules = modules or ["tc_organ_volumes", "rx_chest"]
    if "tc_organ_volumes" in modules:
        task = "total_fast" if fast else "total"
        exe = shutil.which("totalseg_download_weights")
        try:
            if exe is None:
                raise FileNotFoundError("totalseg_download_weights no está en PATH")
            subprocess.run([exe, "-t", task], check=True)
            status["totalsegmentator"] = f"ok ({task})"
        except Exception as exc:  # noqa: BLE001
            status["totalsegmentator"] = f"se descargará en la primera ejecución ({type(exc).__name__}: {exc})"
    if "rx_chest" in modules:
        try:
            import torchxrayvision as xrv

            xrv.models.DenseNet(weights=DEFAULT_XRV_WEIGHTS)
            status["torchxrayvision"] = f"ok ({DEFAULT_XRV_WEIGHTS})"
        except Exception as exc:  # noqa: BLE001
            status["torchxrayvision"] = f"se descargará en la primera ejecución ({type(exc).__name__}: {exc})"
    for name, st in status.items():
        log(f"pesos {name}: {st}")
    return status


# --------------------------------------------------------------------------- ejecución


def _reset_gpu_peak() -> bool:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _gpu_peak_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            return round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    except Exception:  # noqa: BLE001
        pass
    return None


def parse_cli_payload(stdout: str) -> dict[str, Any]:
    """Último objeto JSON (``{`` al inicio de línea) en la salida de ``medimg-kaggle run-module``.

    Tolera texto previo que algún subproceso del modelo haya escrito directamente en stdout.
    """
    start = 0 if stdout.startswith("{") else stdout.rfind("\n{") + 1
    if start == 0 and not stdout.startswith("{"):
        raise ValueError("no se encontró JSON en la salida del CLI")
    return json.loads(stdout[start:])


def run_module_timed(module_id: str, input_path: Path, output_dir: Path, *, via: str = "python", **opts: Any) -> dict[str, Any]:
    """Ejecuta un módulo y devuelve ``{status, seconds, gpu_peak_mb, result|error}``.

    ``via="python"`` llama a ``medimg_kaggle.modules.run_module`` (el mismo punto
    de entrada que usa el runner de Kaggle) y mide la memoria pico de GPU.
    ``via="cli"`` ejecuta ``medimg-kaggle run-module`` en un subproceso (la
    memoria de GPU de ese proceso no se puede medir desde aquí).
    """
    record: dict[str, Any] = {"module": module_id, "input": str(input_path), "via": via, "opts": dict(opts)}
    start = time.perf_counter()
    try:
        if via == "cli":
            cmd = [sys.executable, "-m", "medimg_kaggle.cli", "run-module", "--module", module_id, "--input", str(input_path), "--out", str(output_dir)]
            for key, value in opts.items():
                cmd += ["--opt", f"{key}={str(value).lower() if isinstance(value, bool) else value}"]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC_DIR), os.environ.get("PYTHONPATH", "")]))}
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if proc.returncode != 0:
                raise RuntimeError(f"medimg-kaggle run-module salió con código {proc.returncode}: {proc.stderr.strip()[-2000:]}")
            record["result"] = parse_cli_payload(proc.stdout)["result"]
            record["gpu_peak_mb"] = None
        else:
            ensure_src_on_path()
            from medimg_kaggle.modules import run_module

            _reset_gpu_peak()
            record["result"] = run_module(module_id, input_path, output_dir=output_dir, **opts)
            record["gpu_peak_mb"] = _gpu_peak_mb()
        record["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - el smoke test reporta y sigue con el otro módulo
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["gpu_peak_mb"] = record.get("gpu_peak_mb")
    record["seconds"] = round(time.perf_counter() - start, 2)
    return record


def top_items(mapping: dict[str, float], n: int = 10) -> list[tuple[str, float]]:
    """Las ``n`` entradas con mayor valor, de mayor a menor."""
    return sorted(((k, float(v)) for k, v in (mapping or {}).items()), key=lambda kv: kv[1], reverse=True)[:n]


def format_report(results: list[dict[str, Any]], gpu: dict[str, Any] | None = None, *, top: int = 15) -> str:
    """Resumen legible: GPU, tiempos, volúmenes de órganos y probabilidades."""
    lines: list[str] = ["=" * 64, "Smoke test medimg-kaggle (solo datos públicos)", "=" * 64]
    if gpu is not None:
        devs = ", ".join(f"{d['name']} ({d['total_memory_gb']} GB)" for d in gpu.get("devices", [])) or "ninguna (CPU)"
        lines.append(f"torch {gpu.get('torch')} | CUDA: {gpu.get('cuda_available')} | GPU: {devs}")
    lines.append("")
    lines.append(f"{'módulo':<20} {'estado':<7} {'segundos':>9} {'GPU pico (MB)':>14}")
    for r in results:
        peak = r.get("gpu_peak_mb")
        lines.append(f"{r['module']:<20} {r['status']:<7} {r['seconds']:>9.2f} {('-' if peak is None else peak):>14}")
    for r in results:
        lines.append("")
        if r["status"] != "ok":
            lines.append(f"[{r['module']}] ERROR: {r.get('error')}")
            continue
        res = r.get("result") or {}
        if r["module"] == "tc_organ_volumes":
            vols = res.get("volumes_cm3") or {}
            lines.append(f"[tc_organ_volumes] {len(vols)} estructuras segmentadas; top {top} por volumen (cm3):")
            lines += [f"  {name:<32} {vol:>10.1f}" for name, vol in top_items(vols, top)]
        elif r["module"] == "rx_chest":
            probs = res.get("pathologies") or {}
            lines.append(f"[rx_chest] probabilidades de patologías (top {top}):")
            lines += [f"  {name:<32} {p:>10.3f}" for name, p in top_items(probs, top)]
    lines += ["", "AVISO: herramienta de investigación; no es un dispositivo médico ni sustituye al radiólogo."]
    return "\n".join(lines)


def run_smoke_test(
    work_dir: Path = DEFAULT_WORK_DIR,
    *,
    modules: list[str] | None = None,
    device: str = "auto",
    fast: bool = True,
    via: str = "python",
    install: bool = True,
    download: bool = True,
    weights: bool = True,
    sample_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Flujo completo. Devuelve el resumen y lo guarda en ``work_dir/smoke_results.json``."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    modules = modules or ["tc_organ_volumes", "rx_chest"]
    keys = [k for k, s in SAMPLES.items() if s.module in modules]

    t0 = time.perf_counter()
    if install:
        install_dependencies()
    ensure_src_on_path()
    timings: dict[str, float] = {"install_s": round(time.perf_counter() - t0, 2)}

    t0 = time.perf_counter()
    paths = dict(sample_paths or {})
    if download:
        paths.update(download_samples(work_dir / "data", [k for k in keys if k not in paths]))
    timings["download_data_s"] = round(time.perf_counter() - t0, 2)

    gpu = gpu_info()
    dev = resolve_device(device)
    log(f"dispositivo: {dev} | {gpu}")

    t0 = time.perf_counter()
    weight_status = download_weights(dev, fast=fast, modules=modules) if weights else {}
    timings["download_weights_s"] = round(time.perf_counter() - t0, 2)

    results = []
    for key in keys:
        sample = SAMPLES[key]
        if key not in paths:
            raise FileNotFoundError(f"falta el ejemplo {key!r}: usa download=True o sample_paths")
        log(f"ejecutando {sample.module} sobre {paths[key]}")
        results.append(
            run_module_timed(sample.module, paths[key], work_dir / "outputs" / sample.module, via=via, **module_opts(sample.module, dev, fast=fast))
        )

    summary = {
        "gpu": gpu,
        "device": dev,
        "timings": timings,
        "weights": weight_status,
        "samples": {k: {"path": str(paths[k]), "source": SAMPLES[k].source, "license": SAMPLES[k].license} for k in keys},
        "results": results,
    }
    out = work_dir / "smoke_results.json"
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(format_report(results, gpu))
    log(f"resultados guardados en {out}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="carpeta de datos/salidas")
    p.add_argument("--only", choices=["tc", "rx"], default=None, help="ejecutar solo un módulo")
    p.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    p.add_argument("--full", action="store_true", help="TotalSegmentator a 1.5 mm (por defecto fast=3 mm)")
    p.add_argument("--via", choices=["python", "cli"], default="python", help="runner en proceso o CLI medimg-kaggle")
    p.add_argument("--skip-install", action="store_true", help="no ejecutar pip install")
    p.add_argument("--skip-weights", action="store_true", help="no pre-descargar pesos")
    p.add_argument("--ct", type=Path, default=None, help="usar un CT público local en vez de descargarlo")
    p.add_argument("--cxr", type=Path, default=None, help="usar una RX pública local en vez de descargarla")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    modules = {"tc": ["tc_organ_volumes"], "rx": ["rx_chest"], None: None}[args.only]
    sample_paths = {k: v for k, v in (("ct", args.ct), ("cxr", args.cxr)) if v is not None}
    summary = run_smoke_test(
        args.work_dir,
        modules=modules,
        device=args.device,
        fast=not args.full,
        via=args.via,
        install=not args.skip_install,
        weights=not args.skip_weights,
        sample_paths=sample_paths,
    )
    return 0 if all(r["status"] == "ok" for r in summary["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
