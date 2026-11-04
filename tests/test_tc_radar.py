"""tc_radar_findings (RADAR): solo mocks y datos sintéticos; sin pesos, sin red, sin pacientes."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")

from medimg_kaggle.catalog import get_model
from medimg_kaggle.modules import get_module, license_gate_mode, run_module
from medimg_kaggle.qa import export
from medimg_kaggle.qa.license_audit import CLINICAL_USE_WARNING, LicenseError, audit, classify
from medimg_kaggle.qa.tc import radar
from medimg_kaggle.qa.tc.radar_vocab import FINDING_IDS, FINDINGS, ORGANS

ROOT = Path(__file__).resolve().parents[1]
ENABLE = {"enable_models": ["radar"], "allow_non_commercial": True}
# Nombre de carpeta/archivo que imita PHI y un UID: nunca debe aparecer en la salida.
CASE_DIR = "SYNTH-PATIENT-77_1.2.840.113619.2.55.3.999"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("MEDIMG_ENABLE_MODELS", "MEDIMG_ALLOW_NON_COMMERCIAL", "MEDIMG_ALLOW_GATED",
                "MEDIMG_RADAR_HF_REPO", "MEDIMG_RADAR_HF_REVISION", "KAGGLE_KERNEL_RUN_TYPE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(radar, "KAGGLE_WORK", Path("/nonexistent-kaggle-working"))


def _ct(tmp_path: Path) -> Path:
    path = tmp_path / CASE_DIR / "abdomen_ce.nii.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 4), np.float32), np.diag([1.0, 1.0, 5.0, 1.0])), str(path))
    return path


def _csv(scores: dict[str, float | str], file_name: str = "case.nii.gz") -> str:
    """CSV con el formato de inference_demo.py: file_name + '<zh> (<Órgano>_<Hallazgo>)'."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["file_name"] + [f"标签{i} ({organ}_{label})" for i, (_, organ, label) in enumerate(FINDINGS)])
    w.writerow([file_name] + [scores.get(fid, "") for fid in FINDING_IDS])
    return "﻿" + buf.getvalue()


SCORES = {"liver.steatotic_liver_disease": 0.91, "liver.cyst": 0.12, "kidney.cyst": 0.66,
          "large_bowel.crohns_disease": 0.03, "stomach.gastrointestinal_stromal_tumor_gist": 0.5}


def _predict(scores=SCORES, calls=None):
    def predict(nifti: Path, work_dir: Path) -> str:
        if calls is not None:
            calls.append(nifti)
        return _csv(scores)
    return predict


# ------------------------------------------------------------------ vocabulario / registro
def test_vocabulary_146_findings_18_organs():
    assert len(FINDINGS) == 146 and len(set(FINDING_IDS)) == 146
    assert len(ORGANS) == 18 and {f[1] for f in FINDINGS} == set(ORGANS)


def test_module_and_catalog_registration():
    mod = get_module("tc_radar_findings")
    assert mod["status"] == "implemented" and mod["models"] == ["radar"] and mod["modality"] == "tc"
    assert license_gate_mode(mod) == "on_use"
    assert "NOT FOR CLINICAL USE" in mod["description"]
    info = classify(get_model("radar"))
    assert info["license_flags"] == ["non_commercial"] and info["status"] == "restricted"
    assert info["default_enabled"] is False and info["enabled_by_default"] is False
    assert info["research_only"] is True and info["clinical_use_warning"] == CLINICAL_USE_WARNING
    assert CLINICAL_USE_WARNING in info["issues"] and "no apto para uso clínico" in CLINICAL_USE_WARNING
    assert info["verified"] is True


def test_license_audit_reports_radar_and_blocks_module():
    rep = audit()
    assert rep["summary"]["research_only"] >= 1
    assert any(i.startswith("radar: no apto para uso clínico") for i in rep["issues"])
    mod = next(m for m in rep["modules"] if m["id"] == "tc_radar_findings")
    assert mod["blocked_models"] == ["radar"] and mod["enabled_by_default"] is False
    _, redacted = export.export_structured(rep, export.schema_for(module_id="common_license_audit"))
    assert redacted == 0


def test_runner_installs_only_light_deps_before_gate():
    text = (ROOT / "kaggle" / "runner_template.py").read_text()
    assert '"tc_radar_findings": ["dicom2nifti", "huggingface_hub"]' in text


# ------------------------------------------------------------------ gate de licencia
@pytest.mark.parametrize("opts", [{}, {"enable_models": ["radar"]}, {"allow_non_commercial": True},
                                  {"enable_models": ["otro"], "allow_non_commercial": True}])
def test_blocked_by_default_and_with_partial_opt_in(tmp_path, opts):
    calls: list = []
    with pytest.raises(LicenseError) as exc:
        run_module("tc_radar_findings", _ct(tmp_path), output_dir=tmp_path / "out",
                   predict=_predict(calls=calls), **opts)
    assert calls == []  # el gate va antes de cualquier inferencia
    assert "no apto para uso clínico" in str(exc.value)
    assert str(tmp_path) not in str(exc.value) and "SYNTH-PATIENT" not in str(exc.value)


def test_gate_runs_before_backend_download(tmp_path):
    class Exploding:
        weights_id = None

        def __call__(self, *a, **k):  # pragma: no cover - must never run
            raise AssertionError("backend called despite license gate")

    with pytest.raises(LicenseError):
        radar.run(_ct(tmp_path), output_dir=tmp_path / "out", backend=Exploding())


def test_enabled_with_kwargs(tmp_path):
    res = run_module("tc_radar_findings", _ct(tmp_path), output_dir=tmp_path / "out", predict=_predict(), **ENABLE)
    assert res["status"] == "ok"


def test_enabled_with_env_vars(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDIMG_ENABLE_MODELS", "radar")
    monkeypatch.setenv("MEDIMG_ALLOW_NON_COMMERCIAL", "1")
    res = run_module("tc_radar_findings", _ct(tmp_path), output_dir=tmp_path / "out", predict=_predict())
    assert res["status"] == "ok"
    monkeypatch.setenv("MEDIMG_ALLOW_NON_COMMERCIAL", "0")
    with pytest.raises(LicenseError):
        run_module("tc_radar_findings", _ct(tmp_path), output_dir=tmp_path / "out", predict=_predict())


# ------------------------------------------------------------------ parseo / resumen
def test_parse_scores_and_summary():
    scores = radar.parse_scores(_csv(SCORES))
    assert len(scores) == 146
    assert scores["liver.steatotic_liver_disease"] == pytest.approx(0.91)
    assert scores["aorta.aortic_dissection"] is None  # celda vacía = órgano no evaluado
    s = radar.summarize(scores, threshold=0.5)
    assert s["flagged"] == ["liver.steatotic_liver_disease", "kidney.cyst", "stomach.gastrointestinal_stromal_tumor_gist"]
    assert s["n_scored"] == 5 and s["n_flagged"] == 3
    assert s["organs"]["Liver"] == {"assessed": True, "n_scored": 2, "n_flagged": 1}
    assert s["organs"]["Aorta"]["assessed"] is False and "Aorta" in s["organs_not_assessed"]


def test_parse_ignores_unknown_columns_and_rejects_bad_values():
    text = _csv(SCORES).replace("file_name,", "file_name,extra (Free text from upstream),", 1)
    text = text.replace("case.nii.gz,", "case.nii.gz,0.99,", 1)
    assert "Free text" not in json.dumps(radar.parse_scores(text))
    with pytest.raises(radar.RadarError):
        radar.parse_scores(_csv({"liver.cyst": "abc"}))
    with pytest.raises(radar.RadarError):
        radar.parse_scores(_csv({"liver.cyst": 1.7}))
    with pytest.raises(radar.RadarError):
        radar.parse_scores("file_name\n")
    with pytest.raises(radar.RadarError):
        radar.parse_scores("file_name,foo (Bar_Baz)\ncase,0.2\n")


# ------------------------------------------------------------------ salida / export
def test_run_output_warning_no_paths_and_allowlist(tmp_path):
    calls: list = []
    ct = _ct(tmp_path)
    res = radar.run(ct, output_dir=tmp_path / "out", predict=_predict(calls=calls), **ENABLE)
    assert calls == [ct]
    assert res["clinical_use_warning"].startswith("No apto para uso clínico")
    assert res["research_only"] is True and res["requires_radiologist_review"] is True and res["validated"] is False
    assert res["license"] == "CC BY-NC-SA 4.0" and res["weights"] == "predict-callable"
    on_disk = (tmp_path / "out" / "tc_radar_findings.json").read_text()
    assert "SYNTH-PATIENT" not in on_disk and "1.2.840" not in on_disk and str(tmp_path) not in on_disk
    assert "abdomen_ce" not in on_disk

    out_dir = tmp_path / "out"
    clean, redacted = export.export_structured(res, export.schema_for(module_id="tc_radar_findings"), output_dir=out_dir)
    assert redacted == 0 and clean["output_path"] == "tc_radar_findings.json"
    assert len(clean["findings"]) == 5 and set(clean["organs"]) == set(ORGANS)


def test_allowlist_redacts_injected_values(tmp_path):
    res = radar.run(_ct(tmp_path), output_dir=tmp_path / "out", predict=_predict(), **ENABLE)
    res["findings"][0]["finding"] = "1.2.840.113619.2.55.3.999"
    res["findings"][1]["id"] = "liver.made_up"
    res["weights"] = "/kaggle/working/radar/damo-radar/ckpt/checkpoint_radar_pretrain.pth"
    res["organs"]["Liver"]["note"] = "SYNTH-PATIENT-77"
    res["patient_name"] = "SYNTH-PATIENT-77"
    clean, redacted = export.export_structured(res, export.schema_for(module_id="tc_radar_findings"),
                                               output_dir=tmp_path / "out")
    text = json.dumps(clean)
    assert redacted == 5
    assert "1.2.840" not in text and "SYNTH-PATIENT" not in text and "checkpoint_radar" not in text
    assert "made_up" not in text


def test_not_assessable_when_no_organ_scored(tmp_path):
    res = radar.run(_ct(tmp_path), output_dir=tmp_path / "out", predict=_predict(scores={}), **ENABLE)
    assert res["status"] == "not_assessable" and res["findings"] == [] and len(res["organs_not_assessed"]) == 18


def test_invalid_threshold(tmp_path):
    with pytest.raises(ValueError):
        radar.run(_ct(tmp_path), output_dir=tmp_path / "out", predict=_predict(), threshold=1.5, **ENABLE)


# ------------------------------------------------------------------ backend Kaggle (mock)
def test_backend_refuses_outside_kaggle_without_downloading(tmp_path):
    called: list = []
    backend = radar.KaggleRadarBackend(work_dir=tmp_path / "w", runner=lambda *a, **k: called.append(a),
                                       downloader=lambda **k: called.append(k))
    with pytest.raises(radar.RadarError) as exc:
        radar.run(_ct(tmp_path), output_dir=tmp_path / "out", backend=backend, **ENABLE)
    assert "Kaggle" in str(exc.value) and str(tmp_path) not in str(exc.value)
    assert called == [] and not (tmp_path / "w").exists()


class _FakeKaggle:
    """runner + downloader falsos: simulan git clone, pip, snapshot_download e inference_demo.py."""

    def __init__(self, scores=SCORES):
        self.cmds: list[list[str]] = []
        self.downloads: list[dict] = []
        self.scores = scores
        self.inputs: list[str] = []

    def runner(self, cmd, **kw):
        self.cmds.append(list(cmd))
        if cmd[:2] == ["git", "clone"]:
            demo = Path(cmd[-1]) / "RADAR_inference"
            demo.mkdir(parents=True)
            (demo / "inference_demo.py").write_text("# synthetic placeholder\n")
        elif len(cmd) > 1 and cmd[1] == "inference_demo.py":
            args = dict(zip(cmd[2::2], cmd[3::2]))
            self.inputs = sorted(p.name for p in Path(args["--img_dir"]).iterdir())
            assert kw["env"]["MODEL_ROOT"].endswith("ckpt")
            out = Path(args["--save_dir"]) / f"RADAR_infer_results_{args['--save_tag']}.csv"
            out.write_text(_csv(self.scores, file_name=self.inputs[0]), encoding="utf-8")

    def downloader(self, **kw):
        self.downloads.append(kw)
        ckpt = Path(kw["local_dir"])
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / radar.CHECKPOINT_NAME).write_bytes(b"synthetic-weights")


def test_backend_in_kaggle_pins_commit_downloads_and_hashes(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    fake = _FakeKaggle()
    backend = radar.KaggleRadarBackend(work_dir=tmp_path / "kaggle_working" / "radar",
                                       runner=fake.runner, downloader=fake.downloader, python="python")
    res = radar.run(_ct(tmp_path), output_dir=tmp_path / "out", backend=backend, **ENABLE)
    assert ["git", "-C", str(backend.code_dir), "checkout", "--quiet", radar.UPSTREAM_COMMIT] in fake.cmds
    assert any(c[:4] == ["python", "-m", "pip", "install"] for c in fake.cmds)
    assert fake.downloads[0]["repo_id"] == "radar-generalist/RADAR"
    assert fake.inputs == ["case.nii.gz"]  # nombre neutro hacia upstream
    expected = hashlib.sha256(b"synthetic-weights").hexdigest()[:16]
    assert res["weights"] == f"radar:sha256-{expected}"
    assert res["flagged"][0] == "liver.steatotic_liver_disease"
    clean, redacted = export.export_structured(res, export.schema_for(module_id="tc_radar_findings"),
                                               output_dir=tmp_path / "out")
    assert redacted == 0
    text = (tmp_path / "out" / "tc_radar_findings.json").read_text()
    assert "kaggle_working" not in text and "SYNTH-PATIENT" not in text and radar.CHECKPOINT_NAME not in text

    # segunda llamada: no vuelve a clonar ni descargar
    n_cmds, n_dl = len(fake.cmds), len(fake.downloads)
    radar.run(_ct(tmp_path), output_dir=tmp_path / "out2", backend=backend, **ENABLE)
    assert len(fake.downloads) == n_dl and not any(c[:2] == ["git", "clone"] for c in fake.cmds[n_cmds:])


def test_backend_hf_repo_override_and_missing_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setenv("MEDIMG_RADAR_HF_REPO", "Alibaba-DAMO-Academy/RADAR")
    fake = _FakeKaggle()
    backend = radar.KaggleRadarBackend(work_dir=tmp_path / "w", runner=fake.runner,
                                       downloader=lambda **kw: fake.downloads.append(kw))
    with pytest.raises(radar.RadarError) as exc:
        radar.run(_ct(tmp_path), output_dir=tmp_path / "out", backend=backend, **ENABLE)
    assert fake.downloads[0]["repo_id"] == "Alibaba-DAMO-Academy/RADAR"
    assert "checkpoint missing" in str(exc.value) and str(tmp_path) not in str(exc.value)


# ------------------------------------------------------------------ runner de Kaggle
def _load_runner(monkeypatch, tmp_path, **env):
    for var in ("MEDIMG_MODULE_ID", "MEDIMG_MODEL_ID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MEDIMG_DATASET", "ds")
    monkeypatch.setenv("MEDIMG_SKIP_PIP", "1")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location(f"runner_radar_{id(env)}", ROOT / "kaggle" / "runner_template.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.KAGGLE_INPUT_ROOT = tmp_path / "input"
    r.KAGGLE_OUTPUT_ROOT = tmp_path / "out"
    return r


def test_runner_blocks_radar_cases_by_default(tmp_path, monkeypatch):
    _ct(tmp_path / "input" / "ds")
    r = _load_runner(monkeypatch, tmp_path, MEDIMG_MODULE_ID="tc_radar_findings")
    assert r.main() == 4
    text = (tmp_path / "out" / "manifest.json").read_text()
    run = json.loads(text)["runs"][0]
    assert run["status"] == "blocked_by_license" and run["error_type"] == "LicenseError"
    assert "SYNTH-PATIENT" not in text and "1.2.840" not in text and str(tmp_path) not in text
    assert not (tmp_path / "kaggle_working").exists()
