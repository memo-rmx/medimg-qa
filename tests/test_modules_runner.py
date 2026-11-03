import json
import importlib.util
from pathlib import Path

import pytest

from medimg_kaggle import jobs
from medimg_kaggle.cli import main
from medimg_kaggle.mcp_server import run_qa_impl
from medimg_kaggle.modules import list_modules

ROOT = Path(__file__).resolve().parents[1]


def test_modules_registry_counts():
    mods = list_modules()
    ids = {m["id"] for m in mods}
    assert {"rx_chest", "common_report_qa", "eco_echo_ef"} <= ids
    for m in mods:
        assert m["priority"] in {"P1", "P2", "P3"}
        assert m["status"] in {"implemented", "stub"}


def test_list_modules_cli(capsys):
    assert main(["list-modules"]) == 0
    assert "common_technical_qa" in capsys.readouterr().out


def test_run_qa_dry_run_and_stub(tmp_path):
    plan = run_qa_impl("rx_chest", str(tmp_path / "x.dcm"))
    assert plan["dry_run"] and plan["implemented"]
    stubs = [m["id"] for m in list_modules() if m["status"] == "stub"]
    if stubs:
        stub = run_qa_impl(stubs[0], "x", dry_run=False)
        assert "error" in stub


def test_run_qa_report_live(tmp_path):
    f = tmp_path / "r.txt"
    f.write_text("Rx de tórax. Neumotórax derecho.", encoding="utf-8")
    out = run_qa_impl("common_report_qa", str(f), dry_run=False)
    assert "result" in out


def test_generate_job_with_module(tmp_path):
    d = jobs.generate_job("torchxrayvision", "u/ds", tmp_path / "job", module_id="rx_chest") \
        if any(m["id"] == "torchxrayvision" for m in __import__("medimg_kaggle.catalog", fromlist=["x"]).list_models()) \
        else jobs.generate_job("totalsegmentator", "u/ds", tmp_path / "job", module_id="rx_chest")
    txt = (d / "runner.py").read_text()
    assert "'rx_chest'" in txt
    assert (d / "modules.yaml").exists() and (d / "catalog").is_dir()


def test_runner_routes_by_modality(tmp_path, monkeypatch):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian

    ds_dir = tmp_path / "input" / "ds" / "ct1"
    ds_dir.mkdir(parents=True)
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(ds_dir / "a.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "CT"
    ds.save_as(ds_dir / "a.dcm")

    monkeypatch.setenv("MEDIMG_MODULE_ID", "rx_chest")
    monkeypatch.setenv("MEDIMG_DATASET", "ds")
    monkeypatch.setenv("MEDIMG_SKIP_PIP", "1")
    spec = importlib.util.spec_from_file_location("runner_t", ROOT / "kaggle" / "runner_template.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.KAGGLE_INPUT_ROOT = tmp_path / "input"
    r.KAGGLE_OUTPUT_ROOT = tmp_path / "out"
    rc = r.main()
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert man["runs"][0]["status"] == "skipped"
    assert rc == 2
