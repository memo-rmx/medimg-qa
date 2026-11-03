"""Light tests for the Kaggle smoke test (no GPU, no network, no model weights)."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "kaggle_smoke_test.py"
NOTEBOOK = ROOT / "notebooks" / "kaggle_smoke_test.ipynb"


@pytest.fixture(scope="module")
def smoke():
    spec = importlib.util.spec_from_file_location("kaggle_smoke_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- samples


def test_samples_are_public_pinned_and_hashed(smoke):
    assert {s.module for s in smoke.SAMPLES.values()} == {"tc_organ_volumes", "rx_chest"}
    for s in smoke.SAMPLES.values():
        assert s.url.startswith("https://raw.githubusercontent.com/")
        # pinned to a full commit sha, not a moving branch
        assert any(len(part) == 40 and all(c in "0123456789abcdef" for c in part) for part in s.url.split("/"))
        assert len(s.sha256) == 64
        assert s.license and s.source


def test_download_file_verifies_sha256(smoke, tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"public sample")
    good = smoke.sha256_of(src)
    dest = smoke.download_file(src.as_uri(), tmp_path / "out" / "a.bin", good)
    assert dest.read_bytes() == b"public sample"
    with pytest.raises(ValueError, match="SHA-256"):
        smoke.download_file(src.as_uri(), tmp_path / "out" / "b.bin", "0" * 64)
    assert not (tmp_path / "out" / "b.bin").exists()
    assert not (tmp_path / "out" / "b.bin.part").exists()


def test_download_file_skips_existing_valid_file(smoke, tmp_path):
    dest = tmp_path / "x.bin"
    dest.write_bytes(b"cached")
    # URL would fail if fetched: existing file with matching hash must short-circuit
    assert smoke.download_file("file:///does/not/exist", dest, smoke.sha256_of(dest)) == dest


# --------------------------------------------------------------------------- helpers


def test_install_dependencies_builds_pip_command(smoke):
    calls = []
    cmd = smoke.install_dependencies(runner=calls.append)
    assert calls == [cmd]
    assert cmd[1:4] == ["-m", "pip", "install"]
    assert "TotalSegmentator" in cmd and "torchxrayvision" in cmd
    assert cmd[-2:] == ["-e", str(ROOT)]


def test_gpu_info_without_torch(smoke, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` raise ImportError
    info = smoke.gpu_info()
    assert info == {"torch": None, "cuda_available": False, "devices": []}
    assert smoke.resolve_device("auto") == "cpu"
    assert smoke.resolve_device("gpu") == "gpu"


def test_gpu_info_with_fake_cuda(smoke, monkeypatch):
    props = types.SimpleNamespace(name="Tesla T4", total_memory=16 * 1024**3)
    cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 2, get_device_properties=lambda i: props)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(__version__="2.x", cuda=cuda))
    info = smoke.gpu_info()
    assert info["cuda_available"] is True
    assert [d["name"] for d in info["devices"]] == ["Tesla T4", "Tesla T4"]
    assert info["devices"][0]["total_memory_gb"] == 16.0
    assert smoke.resolve_device("auto") == "gpu"


def test_module_opts_maps_device_names(smoke):
    assert smoke.module_opts("tc_organ_volumes", "gpu", fast=False) == {"device": "gpu", "fast": False}
    assert smoke.module_opts("rx_chest", "gpu")["device"] == "cuda"
    assert smoke.module_opts("rx_chest", "cpu")["device"] == "cpu"


def test_top_items_and_report(smoke):
    assert smoke.top_items({"a": 1, "b": 3, "c": 2}, 2) == [("b", 3.0), ("c", 2.0)]
    results = [
        {"module": "tc_organ_volumes", "status": "ok", "seconds": 12.3, "gpu_peak_mb": 2048.0,
         "result": {"volumes_cm3": {"liver": 1500.0, "spleen": 200.0}}},
        {"module": "rx_chest", "status": "ok", "seconds": 0.8, "gpu_peak_mb": None,
         "result": {"pathologies": {"Effusion": 0.61, "Mass": 0.12}}},
    ]
    gpu = {"torch": "2.x", "cuda_available": True, "devices": [{"name": "Tesla T4", "total_memory_gb": 15.0}]}
    text = smoke.format_report(results, gpu)
    assert "Tesla T4" in text and "liver" in text and "Effusion" in text and "2048.0" in text
    assert text.index("liver") < text.index("spleen")
    err = smoke.format_report([{"module": "rx_chest", "status": "error", "seconds": 0.1, "error": "boom"}])
    assert "ERROR: boom" in err


# --------------------------------------------------------------------------- execution


def test_run_module_timed_success_and_error(smoke, tmp_path, monkeypatch):
    from medimg_kaggle import modules

    seen = {}

    def fake_run_module(module_id, study, **opts):
        seen.update(module=module_id, study=study, **opts)
        if module_id == "rx_chest":
            raise RuntimeError("torchxrayvision is not installed")
        return {"volumes_cm3": {"liver": 1.0}}

    monkeypatch.setattr(modules, "run_module", fake_run_module)
    ok = smoke.run_module_timed("tc_organ_volumes", tmp_path / "ct.nii.gz", tmp_path / "o", device="cpu", fast=True)
    assert ok["status"] == "ok" and ok["result"]["volumes_cm3"] == {"liver": 1.0}
    assert seen["output_dir"] == tmp_path / "o" and seen["device"] == "cpu"
    assert ok["seconds"] >= 0
    bad = smoke.run_module_timed("rx_chest", tmp_path / "x.png", tmp_path / "o2")
    assert bad["status"] == "error" and "not installed" in bad["error"]


def test_main_end_to_end_with_mocked_modules(smoke, tmp_path, monkeypatch, capsys):
    from medimg_kaggle import modules

    def fake_run_module(module_id, study, **opts):
        if module_id == "tc_organ_volumes":
            return {"volumes_cm3": {"liver": 1600.0}, "segmentation_path": "seg.nii.gz"}
        return {"pathologies": {"Cardiomegaly": 0.4}, "output_path": "p.json"}

    monkeypatch.setattr(modules, "run_module", fake_run_module)
    monkeypatch.setitem(sys.modules, "torch", None)
    ct, cxr = tmp_path / "ct.nii.gz", tmp_path / "cxr.png"
    ct.write_bytes(b"x")
    cxr.write_bytes(b"x")
    rc = smoke.main(["--work-dir", str(tmp_path / "w"), "--skip-install", "--skip-weights", "--ct", str(ct), "--cxr", str(cxr)])
    assert rc == 0
    summary = json.loads((tmp_path / "w" / "smoke_results.json").read_text())
    assert summary["device"] == "cpu"
    assert [r["module"] for r in summary["results"]] == ["tc_organ_volumes", "rx_chest"]
    assert summary["results"][1]["opts"]["device"] == "cpu"
    out = capsys.readouterr().out
    assert "liver" in out and "Cardiomegaly" in out


def test_main_only_rx_returns_1_on_failure(smoke, tmp_path, monkeypatch):
    from medimg_kaggle import modules

    def boom(module_id, study, **opts):
        raise RuntimeError("no weights")

    monkeypatch.setattr(modules, "run_module", boom)
    monkeypatch.setitem(sys.modules, "torch", None)
    cxr = tmp_path / "cxr.png"
    cxr.write_bytes(b"x")
    rc = smoke.main(["--work-dir", str(tmp_path / "w"), "--skip-install", "--skip-weights", "--only", "rx", "--cxr", str(cxr)])
    assert rc == 1
    summary = json.loads((tmp_path / "w" / "smoke_results.json").read_text())
    assert [r["module"] for r in summary["results"]] == ["rx_chest"]


# --------------------------------------------------------------------------- CLI run-module


def test_cli_run_module_prints_json(tmp_path, monkeypatch, capsys):
    from medimg_kaggle import cli, modules

    captured = {}

    def fake_run_module(module_id, study, **opts):
        captured.update(module=module_id, study=study, **opts)
        return {"pathologies": {"Effusion": 0.5}}

    monkeypatch.setattr(modules, "run_module", fake_run_module)
    rc = cli.main(["run-module", "--module", "rx_chest", "--input", "x.png", "--out", str(tmp_path),
                   "--opt", "device=cuda", "--opt", "fast=true", "--opt", "n=3"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["result"]["pathologies"]["Effusion"] == 0.5
    assert captured == {"module": "rx_chest", "study": "x.png", "output_dir": str(tmp_path), "device": "cuda", "fast": True, "n": 3}


def test_cli_run_module_stub_returns_error(capsys):
    from medimg_kaggle import cli

    assert cli.main(["run-module", "--module", "tc_cac", "--input", "x.nii.gz"]) == 1
    assert "no implementation" in capsys.readouterr().err


# --------------------------------------------------------------------------- notebook


def test_notebook_is_valid_and_uses_smoke_helpers():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for needle in (
        "install_dependencies",
        "download_samples",
        "download_weights",
        '"tc_organ_volumes"',
        '"rx_chest"',
        "medimg-kaggle run-module",
        "nvidia_smi",
        "format_report",
    ):
        assert needle in code, needle
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None  # committed without outputs
            src = "".join(cell["source"])
            compile("\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!")), "<cell>", "exec")


def test_docs_exist_in_spanish():
    text = (ROOT / "docs" / "kaggle_prueba.md").read_text(encoding="utf-8")
    assert "GPU T4" in text and "Internet" in text and "datos de pacientes reales" in text


# --------------------------------------------------------------------------- rx adapter PNG + device


def test_rx_adapter_loads_png(tmp_path):
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    from medimg_kaggle.adapters.torchxrayvision_adapter import _load_pixel_array

    arr = (np.arange(64 * 32, dtype=np.uint16).reshape(64, 32) % 256).astype("uint8")
    Image.fromarray(arr).convert("RGB").save(tmp_path / "cxr.png")
    img = _load_pixel_array(tmp_path / "cxr.png")
    assert img.shape == (64, 32) and img.dtype == np.float32
    assert img.max() == 255.0


def test_organ_volumes_uses_upstream_label_names(monkeypatch):
    from medimg_kaggle.qa import organ_volumes

    fake = types.ModuleType("totalsegmentator.map_to_binary")
    fake.class_map = {"total": {1: "spleen", 5: "liver"}}
    monkeypatch.setitem(sys.modules, "totalsegmentator", types.ModuleType("totalsegmentator"))
    monkeypatch.setitem(sys.modules, "totalsegmentator.map_to_binary", fake)
    assert organ_volumes._upstream_label_names("total") == {1: "spleen", 5: "liver"}
    monkeypatch.setitem(sys.modules, "totalsegmentator.map_to_binary", None)
    assert organ_volumes._upstream_label_names("total") == {}


def test_parse_cli_payload_ignores_upstream_noise(smoke):
    payload = {"module": "tc_organ_volumes", "result": {"volumes_cm3": {"liver": 1.0}}}
    noisy = "Processing 297...\n{not json\n" + json.dumps(payload, indent=2) + "\n"
    assert smoke.parse_cli_payload(noisy) == payload
    assert smoke.parse_cli_payload(json.dumps(payload, indent=2)) == payload
    with pytest.raises(ValueError):
        smoke.parse_cli_payload("only progress output\n")


def test_cli_run_module_keeps_stdout_json_only(monkeypatch, capsys):
    from medimg_kaggle import cli, modules

    def chatty(module_id, study, **opts):
        print("Predicting...")  # like TotalSegmentator's progress output
        return {"ok": True}

    monkeypatch.setattr(modules, "run_module", chatty)
    assert cli.main(["run-module", "--module", "rx_chest", "--input", "x.png"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["result"] == {"ok": True}
    assert "Predicting..." in err
