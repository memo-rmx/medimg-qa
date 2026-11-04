"""Tests for the common modules: prior comparison, whole-study technical QA, license audit.

Synthetic data only (no patient data, no network, no model weights).
"""

import importlib.util
import json
from pathlib import Path

import pytest

from medimg_kaggle.catalog import list_models
from medimg_kaggle.modules import get_module, registered_implementations, run_module
from medimg_kaggle.qa import license_audit, prior_comparison

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------- prior comparison
PRIOR = {
    "identity": {"patient_pseudo_id": "pt-synthetic01", "study_pseudo_id": "st-prior01"},
    "study_date": "2025-01-01",
    "modality": "CT",
    "findings": [
        {"id": "n1", "label": "nodule", "location": "LSD", "size_mm": 6.0, "volume_mm3": 100.0},
        {"label": "nodule", "location": "LII", "size_mm": 8.0},
        {"label": "nodule", "size_mm": 5.0, "centroid_mm": [10, 10, 10]},
        {"label": "effusion", "location": "right"},
    ],
    "measurements": {"liver_cm3": 1500.0, "spleen_cm3": 200.0},
}
CURRENT = {
    "identity": {"patient_pseudo_id": "pt-synthetic01", "study_pseudo_id": "st-current01"},
    "study_date": "2025-07-01",
    "modality": "CT",
    "findings": [
        {"id": "n1", "label": "nodule", "location": "LSD", "size_mm": 9.0, "volume_mm3": 200.0},
        {"label": "nodule", "location": "LII", "size_mm": 8.5},
        {"label": "nodule", "size_mm": 5.0, "centroid_mm": [12, 11, 10]},
        {"label": "nodule", "location": "LM", "size_mm": 4.0},
    ],
    "measurements": {"liver_cm3": 1520.0, "spleen_cm3": 260.0},
}


def _fd(finding_id):
    from medimg_kaggle.qa.contract import pseudonymize

    return pseudonymize(finding_id, "fd")


def _by(findings, **kw):
    return [f for f in findings if all(f.get(k) == v for k, v in kw.items())]


def test_prior_comparison_classifies_findings():
    r = prior_comparison.compare(CURRENT, PRIOR)
    f = r["findings"]
    n1 = _by(f, id=_fd("n1"))[0]
    assert n1["status"] == "increased" and n1["matched_by"] == "id"
    assert n1["volume_doubling_time_days"] == pytest.approx(181.0, abs=0.1)  # 181 days, volume x2
    assert _by(f, location="LII")[0]["status"] == "stable"  # +0.5 mm < 2 mm
    centroid = [x for x in f if str(x.get("matched_by", "")).startswith("centroid")]
    assert len(centroid) == 1 and centroid[0]["status"] == "stable"
    assert _by(f, location="LM")[0]["status"] == "new"
    assert _by(f, label="effusion")[0]["status"] == "resolved"
    assert r["interval_days"] == 181
    assert r["identity"]["status"] == "verified"
    assert r["summary"] == {"increased": 1, "stable": 2, "new": 1, "resolved": 1}
    assert r["measurements"]["liver_cm3"]["status"] == "stable"
    assert r["measurements"]["spleen_cm3"]["status"] == "increased"
    assert any("new finding" in i for i in r["issues"])
    assert any("increased" in i for i in r["issues"])


def test_prior_comparison_consistency_issues_and_thresholds():
    r = prior_comparison.compare({"identity": CURRENT["identity"], "study_date": "20240101", "modality": "MR"},
                                 {"identity": PRIOR["identity"], "study_date": "2024-06-01", "modality": "CT"})
    assert any("after the current" in i for i in r["issues"])
    assert any("modality differs" in i for i in r["issues"])
    loose = prior_comparison.compare(CURRENT, PRIOR, size_rel_threshold=0.9)
    assert _by(loose["findings"], id=_fd("n1"))[0]["status"] == "stable"
    with pytest.raises(TypeError):
        prior_comparison.compare(CURRENT, PRIOR, bogus=1)


def test_prior_comparison_via_run_module_with_sidecar(tmp_path):
    cur = tmp_path / "case1.json"
    cur.write_text(json.dumps(CURRENT), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        run_module("common_prior_comparison", cur)
    (tmp_path / "case1.prior.json").write_text(json.dumps(PRIOR), encoding="utf-8")
    r = run_module("common_prior_comparison", cur, output_dir=tmp_path / "out", order=None)
    assert r["summary"]["new"] == 1
    r2 = run_module("common_prior_comparison", cur, prior=PRIOR, size_abs_threshold_mm=10)
    assert _by(r2["findings"], id=_fd("n1"))[0]["status"] == "stable"


def test_runner_prior_comparison_discovers_json(tmp_path, monkeypatch):
    ds = tmp_path / "input" / "ds"
    ds.mkdir(parents=True)
    (ds / "a.json").write_text(json.dumps(CURRENT), encoding="utf-8")
    (ds / "a.prior.json").write_text(json.dumps(PRIOR), encoding="utf-8")
    monkeypatch.setenv("MEDIMG_MODULE_ID", "common_prior_comparison")
    monkeypatch.setenv("MEDIMG_DATASET", "ds")
    monkeypatch.setenv("MEDIMG_SKIP_PIP", "1")
    spec = importlib.util.spec_from_file_location("runner_prior", ROOT / "kaggle" / "runner_template.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.KAGGLE_INPUT_ROOT = tmp_path / "input"
    r.KAGGLE_OUTPUT_ROOT = tmp_path / "out"
    assert r.main() == 0
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert len(man["runs"]) == 1 and man["runs"][0]["status"] == "ok"


# --------------------------------------------------------------- technical QA (all instances)
def _dcm(path, **tags):
    pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    for k, v in tags.items():
        setattr(ds, k, v)
    ds.save_as(path)
    return path


def test_technical_qa_reads_every_instance(tmp_path):
    from medimg_kaggle.qa import technical_qa

    study = "1.2.3.4"
    _dcm(tmp_path / "s1" / "1.dcm", StudyInstanceUID=study, SeriesInstanceUID="1.1", Modality="MG",
         BodyPartExamined="BREAST", Laterality="R", SeriesDescription="CC")
    _dcm(tmp_path / "s1" / "2.dcm", StudyInstanceUID=study, SeriesInstanceUID="1.1", Modality="MG",
         BodyPartExamined="BREAST", Laterality="R", SeriesDescription="CC")
    # Later instance with the wrong side and a missing body part: invisible to first-file sampling.
    _dcm(tmp_path / "s2" / "3.dcm", StudyInstanceUID=study, SeriesInstanceUID="1.2", Modality="MG",
         ImageLaterality="L", SeriesDescription="MLO")
    (tmp_path / "notes.txt").write_text("not dicom")

    r = technical_qa.run(tmp_path, order={"modality": "MG", "body_part": "BREAST", "laterality": "R",
                                          "series_keywords": ["CC", "MLO", "ML"]})
    assert r["n_instances"] == 3 and r["n_series"] == 2
    assert r["order_compared"] is True
    assert r["lateralities"] == ["L", "R"]
    assert any("laterality mismatch" in i and "'L'" in i and "1/3" in i for i in r["issues"])
    assert any("missing BodyPartExamined in 1/3" in i for i in r["issues"])
    assert not any("ordered-study terms" in i for i in r["issues"])  # CC, MLO and ML all found across series

    r2 = technical_qa.run(tmp_path, order={"series_keywords": ["AXILAR"]})
    assert any("AXILAR" in i for i in r2["issues"])
    capped = technical_qa.run(tmp_path, max_files=1)
    assert capped["n_instances"] == 1


def test_technical_qa_without_order_reports_consistency(tmp_path):
    from medimg_kaggle.qa import technical_qa

    _dcm(tmp_path / "a.dcm", StudyInstanceUID="1.1", SeriesInstanceUID="9.1", Modality="CT")
    _dcm(tmp_path / "b.dcm", StudyInstanceUID="1.2", SeriesInstanceUID="9.2", Modality="MR")
    r = run_module("common_technical_qa", tmp_path)
    assert r["order_compared"] is False
    assert any("StudyInstanceUIDs" in i for i in r["issues"])
    assert any("mixes modalities" in i for i in r["issues"])
    with pytest.raises(FileNotFoundError):
        technical_qa.run(tmp_path / "empty_dir_does_not_exist")


# --------------------------------------------------------------- license audit
def test_classify_and_hedged_permissive_claim():
    ok = license_audit.classify({"id": "a", "license_flags": ["none"], "license_weights": "Apache-2.0",
                                 "license_source": ["https://example.org/LICENSE"], "license_verified": "2026-01-01"})
    assert ok["status"] == "permissive" and ok["verified"] and ok["issues"] == []
    hedged = license_audit.classify({"id": "b", "license_flags": ["none"], "license_weights": "Apache-2.0 (confirm bundle)"})
    assert not hedged["verified"]
    assert any("hedged" in i for i in hedged["issues"])
    nc = license_audit.classify({"id": "c", "license_flags": ["custom", "non_commercial"], "license_weights": "x"})
    assert nc["status"] == "restricted" and nc["enabled_by_default"] is False
    unk = license_audit.classify({"id": "d", "license_flags": ["custom"], "license_weights": "unknown"})
    assert unk["status"] == "review" and "weight terms unknown" in unk["issues"]


def test_ensure_model_allowed_blocks_restricted_by_default(monkeypatch):
    monkeypatch.delenv("MEDIMG_ALLOW_NON_COMMERCIAL", raising=False)
    monkeypatch.delenv("MEDIMG_ALLOW_GATED", raising=False)
    with pytest.raises(license_audit.LicenseError, match="non_commercial"):
        license_audit.ensure_model_allowed("mlx-generate-ctmr")
    with pytest.raises(license_audit.LicenseError, match="gated"):
        license_audit.ensure_model_allowed("medgemma")
    assert license_audit.ensure_model_allowed("medgemma", allow_gated=True)["status"] == "restricted"
    monkeypatch.setenv("MEDIMG_ALLOW_NON_COMMERCIAL", "1")
    assert license_audit.ensure_model_allowed("biomedparse")["id"] == "biomedparse"
    assert license_audit.ensure_model_allowed("mlxradiomics")["status"] == "permissive"


def test_license_audit_whole_catalog():
    r = run_module("common_license_audit", "catalog-default")
    assert r["summary"]["total"] == len(list_models())
    assert r["summary"]["verified"] + r["summary"]["unverified"] == r["summary"]["total"]
    ids = {m["id"]: m for m in r["models"]}
    assert ids["mlx-generate-ctmr"]["status"] == "restricted"
    mods = {m["id"]: m for m in r["modules"]}
    assert mods["common_license_audit"]["enabled_by_default"] is True
    # Every restricted dependency is surfaced at module level.
    for m in r["modules"]:
        for dep in m["blocked_models"]:
            assert not ids[dep]["enabled_by_default"] and not m["enabled_by_default"]


def test_common_catalog_entries_are_verified():
    common = (ROOT / "models" / "catalog" / "common.yaml").read_text(encoding="utf-8")
    import yaml

    for entry in yaml.safe_load(common)["models"]:
        info = license_audit.classify(entry)
        assert info["verified"], f"{entry['id']} lacks license_source"
        assert entry.get("license_verified"), entry["id"]
        assert not any("hedged" in i for i in info["issues"]), (entry["id"], info["issues"])


def test_common_modules_registered_as_implemented():
    for mid in ("common_prior_comparison", "common_license_audit", "common_technical_qa"):
        assert get_module(mid)["status"] == "implemented"
        assert mid in registered_implementations()


# =============================================================== common contract (review fixes)
from medimg_kaggle.qa import contract  # noqa: E402
from medimg_kaggle.qa.contract import IdentityError  # noqa: E402


def _study(patient=None, study=None, **extra):
    ident = {k: v for k, v in (("patient_pseudo_id", patient), ("study_pseudo_id", study)) if v is not None}
    return {"identity": ident, **extra} if ident else dict(extra)


# --- 1) identity contract in compare()
def test_compare_rejects_different_patients():
    with pytest.raises(IdentityError, match="different patients"):
        prior_comparison.compare(_study("pt-aaa", "st-1"), _study("pt-bbb", "st-2"))


def test_compare_rejects_same_study_and_raw_uids():
    with pytest.raises(IdentityError, match="same study"):
        prior_comparison.compare(_study("pt-aaa", "st-1"), _study("pt-aaa", "st-1"))
    with pytest.raises(IdentityError, match="raw DICOM UID"):
        prior_comparison.compare(_study("pt-aaa", "1.2.840.10008.99.1"), _study("pt-aaa", "st-2"))


@pytest.mark.parametrize("cur,pri,missing", [
    (_study(None, "st-1"), _study("pt-aaa", "st-2"), "current.patient_pseudo_id"),   # no patient in current
    (_study("pt-aaa", "st-1"), _study(None, "st-2"), "prior.patient_pseudo_id"),     # no patient in prior
    (_study("pt-aaa"), _study("pt-aaa", "st-2"), "current.study_pseudo_id"),         # no study in current
    (_study("pt-aaa", "st-1"), _study("pt-aaa"), "prior.study_pseudo_id"),           # no study in prior
    ({}, {}, "current.patient_pseudo_id"),
])
def test_compare_missing_identity_is_rejected(cur, pri, missing):
    with pytest.raises(IdentityError, match="identity incomplete") as ei:
        prior_comparison.compare(cur, pri)
    assert missing in str(ei.value)
    with pytest.raises(IdentityError):
        contract.check_same_subject(cur, pri)


def test_check_same_subject_rejections_and_verified():
    with pytest.raises(IdentityError, match="same study"):
        contract.check_same_subject(_study("pt-aaa", "st-1"), _study("pt-aaa", "st-1"))
    with pytest.raises(IdentityError, match="different patients"):
        contract.check_same_subject(_study("pt-aaa", "st-1"), _study("pt-bbb", "st-2"))
    with pytest.raises(IdentityError, match="raw DICOM UID"):
        contract.check_same_subject(_study("1.2.840.10008.5.1", "st-1"), _study("pt-aaa", "st-2"))
    ok = contract.check_same_subject(_study("pt-aaa", "st-2"), _study("pt-aaa", "st-1"))
    assert ok == {"status": "verified", "patient_pseudo_id": "pt-aaa",
                  "current_study_pseudo_id": "st-2", "prior_study_pseudo_id": "st-1"}
    assert prior_comparison.compare(_study("pt-aaa", "st-2"), _study("pt-aaa", "st-1"))["identity"]["status"] == "verified"


def test_runner_records_identity_rejection(tmp_path, monkeypatch):
    ds = tmp_path / "input" / "ds"
    ds.mkdir(parents=True)
    (ds / "a.json").write_text(json.dumps(_study("pt-aaa", "st-1")), encoding="utf-8")
    (ds / "a.prior.json").write_text(json.dumps(_study("pt-bbb", "st-0")), encoding="utf-8")
    r = _load_runner(monkeypatch, tmp_path, MEDIMG_MODULE_ID="common_prior_comparison")
    assert r.main() == 2
    run = json.loads((tmp_path / "out" / "manifest.json").read_text())["runs"][0]
    assert run["status"] == "error" and "IdentityError" in run["error"]


# --- 2) license_source and license_sources
def test_classify_merges_license_source_and_sources():
    e = {"id": "x", "license_flags": ["none"], "license_weights": "MIT", "license_verified": "2026-01-01",
         "license_source": "https://a.example/LICENSE",
         "license_sources": ["https://b.example/card", "https://a.example/LICENSE", "not-a-url"]}
    info = license_audit.classify(e)
    assert info["license_source"] == ["https://a.example/LICENSE", "https://b.example/card"]
    assert info["verified"]
    only_plural = license_audit.classify({**e, "license_source": None})
    assert only_plural["license_source"] == ["https://b.example/card", "https://a.example/LICENSE"]


# --- 4) a URL alone is not a verification
@pytest.mark.parametrize("verified_value", [None, "", "pending", "2026-13-40", "2999-01-01"])
def test_url_without_valid_license_verified_is_not_verified(verified_value):
    e = {"id": "x", "license_flags": ["none"], "license_weights": "MIT",
         "license_source": "https://a.example/LICENSE", "license_verified": verified_value}
    info = license_audit.classify(e)
    assert info["verified"] is False
    assert any("license_verified" in i for i in info["issues"])


def test_license_verified_accepts_yaml_date():
    import datetime as dt

    e = {"id": "x", "license_flags": ["none"], "license_weights": "MIT",
         "license_source": "https://a.example/LICENSE", "license_verified": dt.date(2026, 1, 2)}
    assert license_audit.classify(e)["verified"] and license_audit.classify(e)["license_verified"] == "2026-01-02"


# --- 3) default_enabled: false on any entry (custom included) + 5) run_module gate
def _write_registry(tmp_path, monkeypatch, models, module_models):
    import yaml

    cat = tmp_path / "catalog"
    cat.mkdir()
    base = {"medmlx_package": "-", "name": "synthetic", "modality": "-", "task": "-", "upstream_repo": "-",
            "weights_source": "-", "license_code": "-", "license_weights": "x", "approx_vram_gb": "-",
            "pip_install": "-", "notes": "-"}
    (cat / "x.yaml").write_text(yaml.safe_dump({"models": [{**base, **m} for m in models]}), encoding="utf-8")
    mods = tmp_path / "modules.yaml"
    mods.write_text(yaml.safe_dump({"modules": [{
        "id": "common_prior_comparison", "modality": "common", "priority": "P2", "status": "implemented",
        "models": module_models, "description": "synthetic registry"}]}), encoding="utf-8")
    monkeypatch.setenv("MEDIMG_CATALOG_PATH", str(cat))
    monkeypatch.setenv("MEDIMG_MODULES_PATH", str(mods))
    for var in ("MEDIMG_ALLOW_NON_COMMERCIAL", "MEDIMG_ALLOW_GATED", "MEDIMG_ENABLE_MODELS"):
        monkeypatch.delenv(var, raising=False)
    return cat


def test_default_enabled_false_blocks_even_custom(tmp_path, monkeypatch):
    cat = _write_registry(tmp_path, monkeypatch, [
        {"id": "custom_off", "license_flags": ["custom"], "default_enabled": False},
        {"id": "nc_on", "license_flags": ["non_commercial"], "default_enabled": True},
        {"id": "custom_on", "license_flags": ["custom"]},
    ], ["custom_off"])
    info = license_audit.classify({"id": "custom_off", "license_flags": ["custom"], "default_enabled": False})
    assert info["enabled_by_default"] is False and info["status"] == "review"
    with pytest.raises(license_audit.LicenseError, match="default_enabled"):
        license_audit.ensure_model_allowed("custom_off", catalog_path=cat)
    assert license_audit.ensure_model_allowed("custom_off", enable_models=["custom_off"], catalog_path=cat)
    monkeypatch.setenv("MEDIMG_ENABLE_MODELS", "other, custom_off")
    assert license_audit.ensure_model_allowed("custom_off", catalog_path=cat)
    # default_enabled: true never lifts a non_commercial block.
    with pytest.raises(license_audit.LicenseError, match="non_commercial"):
        license_audit.ensure_model_allowed("nc_on", catalog_path=cat)
    assert license_audit.ensure_model_allowed("custom_on", catalog_path=cat)["default_enabled"] is True


def test_run_module_enforces_license_gate(tmp_path, monkeypatch):
    _write_registry(tmp_path, monkeypatch, [
        {"id": "custom_off", "license_flags": ["custom"], "default_enabled": False}], ["custom_off"])
    cur = tmp_path / "c.json"
    cur.write_text(json.dumps(CURRENT), encoding="utf-8")
    with pytest.raises(license_audit.LicenseError):
        run_module("common_prior_comparison", cur, prior=PRIOR)
    # Explicit opt-in lets it run, and the opt-in kwargs are not forwarded to the module.
    r = run_module("common_prior_comparison", cur, prior=PRIOR, enable_models=["custom_off"])
    assert r["identity"]["status"] == "verified"


def test_run_module_blocks_restricted_dependency(tmp_path, monkeypatch):
    _write_registry(tmp_path, monkeypatch, [
        {"id": "gated_m", "license_flags": ["custom", "gated"]}], ["gated_m"])
    cur = tmp_path / "c.json"
    cur.write_text(json.dumps(CURRENT), encoding="utf-8")
    with pytest.raises(license_audit.LicenseError, match="gated"):
        run_module("common_prior_comparison", cur, prior=PRIOR)
    assert run_module("common_prior_comparison", cur, prior=PRIOR, allow_gated=True)["summary"]


# --- 5) runner gate
def _load_runner(monkeypatch, tmp_path, **env):
    for var in ("MEDIMG_MODULE_ID", "MEDIMG_MODEL_ID", "MEDIMG_ALLOW_NON_COMMERCIAL", "MEDIMG_ALLOW_GATED",
                "MEDIMG_ENABLE_MODELS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MEDIMG_DATASET", "ds")
    monkeypatch.setenv("MEDIMG_SKIP_PIP", "1")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location(f"runner_{len(env)}_{id(env)}", ROOT / "kaggle" / "runner_template.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.KAGGLE_INPUT_ROOT = tmp_path / "input"
    r.KAGGLE_OUTPUT_ROOT = tmp_path / "out"
    return r


def test_runner_blocks_restricted_module_and_model(tmp_path, monkeypatch):
    (tmp_path / "input" / "ds").mkdir(parents=True)
    r = _load_runner(monkeypatch, tmp_path, MEDIMG_MODULE_ID="eco_echo_ef")  # echonet_dynamic: non_commercial
    assert r.main() == 4
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert man["status"] == "blocked_by_license" and "non_commercial" in man["reason"] and man["runs"] == []

    r = _load_runner(monkeypatch, tmp_path, MEDIMG_MODEL_ID="medgemma")  # gated
    assert r.main() == 4
    r = _load_runner(monkeypatch, tmp_path, MEDIMG_MODEL_ID="medgemma", MEDIMG_ALLOW_GATED="1")
    assert r.license_gate() is None


def test_generate_job_bakes_license_opt_ins(tmp_path):
    from medimg_kaggle import jobs

    plain = (jobs.generate_job("medgemma", "u/ds", tmp_path / "a") / "runner.py").read_text()
    assert 'os.environ.get("MEDIMG_ALLOW_GATED", \'\')' in plain
    txt = (jobs.generate_job("medgemma", "u/ds", tmp_path / "b", allow_gated=True,
                             enable_models=["m1", "m2"]) / "runner.py").read_text()
    assert 'os.environ.get("MEDIMG_ALLOW_GATED", \'1\')' in txt
    assert 'os.environ.get("MEDIMG_ENABLE_MODELS", \'m1,m2\')' in txt


# --- 6) pseudonymized technical QA export
def test_technical_qa_export_is_pseudonymized(tmp_path, monkeypatch):
    from medimg_kaggle.qa import technical_qa

    monkeypatch.setenv("MEDIMG_PSEUDO_KEY", "test-key-synthetic")
    study_uid, series_uid, patient = "1.2.826.0.1.3680043.99.1", "1.2.826.0.1.3680043.99.1.2", "SYNTH-PATIENT-42"
    case = tmp_path / "SYNTH-PATIENT-42_case"
    _dcm(case / "IM0001.dcm", StudyInstanceUID=study_uid, SeriesInstanceUID=series_uid, PatientID=patient,
         Modality="CT", SeriesDescription="TORAX")
    _dcm(case / "IM0002.dcm", StudyInstanceUID=study_uid, Modality="CT", PatientID=patient)  # no series UID

    r = technical_qa.run(case, order={"modality": "CT"})
    dumped = json.dumps(r)
    for raw in (study_uid, series_uid, patient, str(tmp_path), "IM0001", "SYNTH-PATIENT-42_case"):
        assert raw not in dumped, raw
    assert r["identity"]["patient_pseudo_id"].startswith("pt-")
    assert r["identity"]["study_pseudo_id"].startswith("st-")
    assert r["dicom_file"].startswith("file-")
    assert all(s["series_pseudo_id"].startswith("se-") for s in r["series"])
    assert r["pseudonymization"]["key"] == "env"
    # Stable with the same key (linkable current/prior), different with another key.
    assert technical_qa.run(case)["identity"] == r["identity"]
    monkeypatch.setenv("MEDIMG_PSEUDO_KEY", "another-key")
    assert technical_qa.run(case)["identity"] != r["identity"]


def test_technical_qa_identity_feeds_prior_comparison(tmp_path, monkeypatch):
    from medimg_kaggle.qa import technical_qa

    monkeypatch.setenv("MEDIMG_PSEUDO_KEY", "k")
    _dcm(tmp_path / "cur" / "a.dcm", StudyInstanceUID="1.2.3.2", PatientID="P1", Modality="CT")
    _dcm(tmp_path / "pri" / "a.dcm", StudyInstanceUID="1.2.3.1", PatientID="P1", Modality="CT")
    _dcm(tmp_path / "other" / "a.dcm", StudyInstanceUID="1.2.3.9", PatientID="P2", Modality="CT")
    ident = {k: technical_qa.run(tmp_path / k)["identity"] for k in ("cur", "pri", "other")}
    ok = prior_comparison.compare({"identity": ident["cur"]}, {"identity": ident["pri"]})
    assert ok["identity"]["status"] == "verified"
    with pytest.raises(IdentityError):
        prior_comparison.compare({"identity": ident["cur"]}, {"identity": ident["other"]})


def test_pseudonymize_helpers():
    assert contract.pseudonymize(None) is None and contract.pseudonymize("  ") is None
    a = contract.pseudonymize("1.2.3", "st")
    assert a.startswith("st-") and a == contract.pseudonymize("1.2.3", "st") != contract.pseudonymize("1.2.3", "se")
    assert contract.looks_like_raw_uid("1.2.840.10008") and not contract.looks_like_raw_uid("st-abc")


# --- 7) manifest export: pseudonymized case ids and scrubbed errors
def test_case_pseudo_id_and_scrub_text(monkeypatch):
    monkeypatch.setenv("MEDIMG_PSEUDO_KEY", "test-key-synthetic")
    cid = contract.case_pseudo_id(Path("SYNTH-PATIENT-42_case") / "IM0001.dcm")
    assert cid.startswith("file-") and "SYNTH" not in cid and "IM0001" not in cid
    assert cid == contract.case_pseudo_id("SYNTH-PATIENT-42_case/IM0001.dcm")  # stable, posix-normalized

    ds = Path("/kaggle/input/ds")
    inp = ds / "SYNTH-PATIENT-42_case" / "IM0001.dcm"
    hide = contract.input_replacements(inp, ds)
    msg = (f"cannot read {inp} (SYNTH-PATIENT-42_case/IM0001.dcm, stem IM0001) in {ds}; "
           "uid 1.2.826.0.1.3680043.99.1; see /usr/lib/python3/site.py and C:\\data\\x.dcm; size 3.5")
    out = contract.scrub_text(msg, hide)
    for raw in ("/kaggle", "SYNTH-PATIENT-42", "IM0001", "1.2.826", "/usr/lib", "C:\\data"):
        assert raw not in out, (raw, out)
    assert "<input>" in out and "<uid>" in out and "<path>" in out and "size 3.5" in out
    # Structured results: paths hidden, bare stems left alone.
    meta = contract.scrub_obj({"src": str(inp), "label": "IM0001"},
                              contract.input_replacements(inp, ds, stems=False))
    assert meta == {"src": "<input>", "label": "IM0001"}
    err = contract.describe_exception(FileNotFoundError(f"input not found: {inp}"), hide)
    assert err == {"type": "FileNotFoundError", "message": "input not found: <input>"}


def test_runner_manifest_has_no_original_names_or_paths(tmp_path, monkeypatch):
    """main() with a fake adapter that fails quoting the input path: nothing original reaches the manifest."""
    monkeypatch.setenv("MEDIMG_PSEUDO_KEY", "test-key-synthetic")
    ds = tmp_path / "input" / "ds"
    names = [("SYNTH-PATIENT-42_case", "scan_secret.nii.gz"), ("SYNTH-PATIENT-43_case", "scan_ok.nii.gz")]
    for folder, fname in names:
        (ds / folder).mkdir(parents=True)
        (ds / folder / fname).write_bytes(b"synthetic")

    from medimg_kaggle import adapters
    from medimg_kaggle.adapters.base import RunResult

    class FakeAdapter:
        def run(self, input_path, output_dir):
            if "secret" in input_path.name:
                raise RuntimeError(f"cannot open {input_path} (case {input_path.parent.name}, uid 1.2.826.0.1.99.7)")
            output_dir.mkdir(parents=True, exist_ok=True)
            return RunResult(output_path=output_dir / "seg.nii.gz",
                             metadata={"input": str(input_path), "task": "total", "fast": True})

    monkeypatch.setattr(adapters, "get_adapter", lambda model_id: FakeAdapter())
    r = _load_runner(monkeypatch, tmp_path, MEDIMG_MODEL_ID="totalsegmentator")
    assert r.main() == 3  # one ok, one error
    text = (tmp_path / "out" / "manifest.json").read_text()
    man = json.loads(text)
    for raw in (str(tmp_path / "input"), "input/ds", "SYNTH-PATIENT", "scan_secret", "scan_ok", "1.2.826", "Traceback"):
        assert raw not in text, raw
    assert all(run["input"].startswith("file-") for run in man["runs"])
    assert all(run["output_dir"] == run["input"] for run in man["runs"])  # relative to the outputs root
    assert sorted(p.name for p in (tmp_path / "out").iterdir() if p.is_dir()) == sorted(
        run["input"] for run in man["runs"] if run["status"] == "ok")
    err = next(run for run in man["runs"] if run["status"] == "error")
    assert err["error_type"] == "RuntimeError" and "traceback" not in err
    assert err["error"].startswith("RuntimeError: cannot open <input>") and "<uid>" in err["error"]
    ok = next(run for run in man["runs"] if run["status"] == "ok")
    assert ok["metadata"] == {"task": "total", "fast": True}  # "input" is not in the allowlist
    assert ok["redacted_fields"] == 1 and ok["output_path"] == "seg.nii.gz"


# --- 8) allowlist for structured exports
def test_export_allowlist_keeps_only_authorized_fields(tmp_path):
    from medimg_kaggle.qa import export

    out = tmp_path / "out" / "file-abc"
    (out / "sub").mkdir(parents=True)
    ds = tmp_path / "input" / "ds"
    inp = ds / "SYNTH-PATIENT-42_case" / "IM0001.dcm"
    uid = "1.2.840.113619.2.55.3.604688119.971.1"
    raw = {
        "segmentation_path": str(out / "sub" / "seg.nii.gz"),       # authorized output path
        "voxel_volume_mm3": 1.5,
        "volumes_cm3": {"liver": 1500.0, uid: 1.0, "bad/key": 2.0},  # UID / path-like keys dropped
        "metadata": {"task": uid, "fast": True, "device": "/mnt/otro/paciente.dcm",
                     "upstream": "https://github.com/wasserth/TotalSegmentator", "input": str(inp)},
        "patient_name": "SYNTH^PATIENT",                             # unauthorized key
    }
    clean, redacted = export.export_structured(
        raw, export.schema_for(module_id="tc_organ_volumes"), output_dir=out,
        replacements={str(inp): "<input>"})
    assert clean == {
        "segmentation_path": "sub/seg.nii.gz",
        "voxel_volume_mm3": 1.5,
        "volumes_cm3": {"liver": 1500.0},
        "metadata": {"task": export.REDACTED, "fast": True, "device": export.REDACTED,
                     "upstream": "https://github.com/wasserth/TotalSegmentator"},
    }
    assert redacted == 6  # 2 map keys + task + device + metadata.input + patient_name
    dumped = json.dumps(clean)
    for leak in (uid, "1.2.840", "/mnt/otro", "paciente", str(tmp_path), "SYNTH", "IM0001"):
        assert leak not in dumped, leak
    # A path outside the case folder is redacted, even inside the outputs root.
    assert export.export_output_path(tmp_path / "out" / "other" / "x.nii.gz", out) == (export.REDACTED, 1)
    assert export.export_output_path("/mnt/otro/paciente.dcm", out) == (export.REDACTED, 1)
    assert export.export_output_path(out / "seg.nii.gz", out) == ("seg.nii.gz", 0)
    # Unknown module/adapter: nothing passes.
    assert export.export_structured({"a": 1}, export.schema_for(module_id="nope")) == ({}, 1)
    # Free text keeps generated messages but scrubs UIDs and absolute paths.
    text, n = export.export_structured({"issues": [f"bad {uid} at /mnt/otro/paciente.dcm"]},
                                       export.schema_for(module_id="common_report_qa"))
    assert text == {"issues": ["bad <uid> at <path>"]} and n == 0


def test_export_allowlist_covers_real_module_outputs():
    from medimg_kaggle.qa import export

    for result, mid in ((prior_comparison.compare(CURRENT, PRIOR), "common_prior_comparison"),
                        (license_audit.run(None), "common_license_audit")):
        clean, redacted = export.export_structured(result, export.schema_for(module_id=mid))
        assert redacted == 0, mid
        assert clean == json.loads(json.dumps(result)), mid


def test_prior_comparison_does_not_export_finding_ids():
    cur = {**CURRENT, "findings": [{"id": "SYNTH-LESION-ACC123", "label": "nodule", "size_mm": 6.0},
                                   {"id": "1.2.840.113619.2.55.3.1", "label": "mass", "size_mm": 4.0}]}
    pri = {**PRIOR, "findings": [{"id": "SYNTH-LESION-ACC123", "label": "nodule", "size_mm": 5.0}]}
    r = prior_comparison.compare(cur, pri)
    dumped = json.dumps(r)
    assert "SYNTH-LESION" not in dumped and "ACC123" not in dumped and "1.2.840" not in dumped
    ids = {f["id"] for f in r["findings"]}
    assert all(i.startswith("fd-") for i in ids) and _fd("SYNTH-LESION-ACC123") in ids
    assert _by(r["findings"], id=_fd("SYNTH-LESION-ACC123"))[0]["matched_by"] == "id"



def test_export_allowlist_covers_technical_qa(tmp_path, monkeypatch):
    from medimg_kaggle.qa import export, technical_qa

    monkeypatch.setenv("MEDIMG_PSEUDO_KEY", "k")
    _dcm(tmp_path / "s" / "a.dcm", StudyInstanceUID="1.2.3.2", SeriesInstanceUID="1.2.3.2.1", PatientID="P1",
         Modality="CT", SeriesDescription="TORAX", SeriesNumber=2)
    result = technical_qa.run(tmp_path / "s", order={"modality": "MR"})
    clean, redacted = export.export_structured(result, export.schema_for(module_id="common_technical_qa"))
    assert redacted == 0 and clean == json.loads(json.dumps(result))


# --- 9) generic pieces shared by modality branches: Pattern, OneOf, license_gate: on_use
def test_export_pattern_and_oneof():
    from medimg_kaggle.qa import export

    weights = export.Pattern(r"[a-z0-9_]{1,64}:sha256-[0-9a-f]{16}|hf:[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+")
    schema = export.Obj({"weights": weights, "value": export.OneOf(export.TOKEN, export.ListOf(export.TOKEN))})
    ok, n = export.export_structured({"weights": "model_x:sha256-0123456789abcdef", "value": ["a", "b"]}, schema)
    assert ok == {"weights": "model_x:sha256-0123456789abcdef", "value": ["a", "b"]} and n == 0
    assert export.export_structured({"value": "single"}, schema) == ({"value": "single"}, 0)
    # Pattern: no full match, a UID, or anything the generic scrub would change -> redacted.
    for bad in ("/mnt/otro/w.pt", "model_x:sha256-0123", "hf:org/1.2.840.113619.2.55", "hf:org/SYNTH-PATIENT-42"):
        clean, n = export.export_structured({"weights": bad}, schema, replacements={"SYNTH-PATIENT-42": "<input>"})
        assert clean == {"weights": export.REDACTED} and n == 1, bad
    # OneOf: a candidate that would need a redaction is not accepted.
    clean, n = export.export_structured({"value": ["ok", "/mnt/otro/paciente.dcm"]}, schema)
    assert clean == {"value": export.REDACTED} and n == 1


def _on_use_registry(tmp_path, monkeypatch, gate="on_use"):
    """Synthetic registry: one non_commercial model and a fake module that uses it only when needed."""
    import yaml

    from medimg_kaggle import modules as mods_mod
    from medimg_kaggle.qa import export

    _write_registry(tmp_path, monkeypatch, [{"id": "nc_model", "license_flags": ["non_commercial"]}], [])
    (tmp_path / "modules.yaml").write_text(yaml.safe_dump({"modules": [{
        "id": "fake_on_use", "modality": "common", "priority": "P2", "status": "implemented",
        "models": ["nc_model"], "license_gate": gate, "description": "synthetic on_use module"}]}), encoding="utf-8")
    seen = {}

    def impl(study_path, **opts):
        seen.update(opts)
        if "needs_model" in Path(study_path).name:
            try:
                license_audit.ensure_model_allowed(
                    "nc_model", allow_non_commercial=opts.get("allow_non_commercial", False),
                    allow_gated=opts.get("allow_gated", False), enable_models=opts.get("enable_models"))
            except license_audit.LicenseError as exc:
                raise license_audit.LicenseError(f"{exc} (input {study_path})") from None
            return {"weights": "nc_model:sha256-0123456789abcdef", "issues": []}
        return {"weights": None, "issues": ["manual landmarks: no model used"]}

    monkeypatch.setitem(mods_mod._IMPLEMENTATIONS, "fake_on_use", impl)
    monkeypatch.setitem(export.MODULE_SCHEMAS, "fake_on_use", export.Obj({
        "weights": export.Pattern(r"[a-z0-9_]{1,64}:sha256-[0-9a-f]{16}"), "issues": export.ListOf(export.TEXT)}))
    return seen


def test_run_module_license_gate_on_use(tmp_path, monkeypatch):
    from medimg_kaggle.modules import ModuleError, license_gate_mode

    seen = _on_use_registry(tmp_path, monkeypatch)
    manual, needs = tmp_path / "case_manual.json", tmp_path / "case_needs_model.json"
    for p in (manual, needs):
        p.write_text("{}", encoding="utf-8")
    # No upfront block: a case that does not use the model runs.
    assert run_module("fake_on_use", manual)["issues"] == ["manual landmarks: no model used"]
    # The module applies the same gate at the point of use.
    with pytest.raises(license_audit.LicenseError, match="non_commercial"):
        run_module("fake_on_use", needs)
    # Opt-ins are forwarded to on_use modules (not consumed by run_module).
    assert run_module("fake_on_use", needs, allow_non_commercial=True)["weights"].startswith("nc_model:")
    assert seen["allow_non_commercial"] is True
    assert license_gate_mode({"id": "m"}) == "upfront"
    with pytest.raises(ModuleError, match="license_gate"):
        license_gate_mode({"id": "m", "license_gate": "later"})


def test_run_module_license_gate_upfront_still_blocks(tmp_path, monkeypatch):
    _on_use_registry(tmp_path, monkeypatch, gate="upfront")
    manual = tmp_path / "case_manual.json"
    manual.write_text("{}", encoding="utf-8")
    with pytest.raises(license_audit.LicenseError):
        run_module("fake_on_use", manual)


def test_runner_on_use_blocks_per_case(tmp_path, monkeypatch):
    _on_use_registry(tmp_path, monkeypatch)
    ds = tmp_path / "input" / "ds"
    (ds / "SYNTH-PATIENT-42_case").mkdir(parents=True)
    (ds / "SYNTH-PATIENT-42_case" / "a_needs_model.nii").write_bytes(b"synthetic")
    r = _load_runner(monkeypatch, tmp_path, MEDIMG_MODULE_ID="fake_on_use")
    assert r.license_gate() is None  # not blocked before installing deps
    assert r.main() == 4  # every considered case refused by the gate
    text = (tmp_path / "out" / "manifest.json").read_text()
    run = json.loads(text)["runs"][0]
    assert run["status"] == "blocked_by_license" and run["error_type"] == "LicenseError"
    assert "SYNTH-PATIENT" not in text and str(tmp_path) not in text and "<input>" in run["error"]

    (ds / "SYNTH-PATIENT-42_case" / "b_manual.nii").write_bytes(b"synthetic")
    r = _load_runner(monkeypatch, tmp_path, MEDIMG_MODULE_ID="fake_on_use")
    assert r.main() == 3  # one ok, one blocked: partial
    runs = json.loads((tmp_path / "out" / "manifest.json").read_text())["runs"]
    assert sorted(x["status"] for x in runs) == ["blocked_by_license", "ok"]
    r = _load_runner(monkeypatch, tmp_path, MEDIMG_MODULE_ID="fake_on_use", MEDIMG_ALLOW_NON_COMMERCIAL="1")
    assert r.main() == 0


def test_research_only_entry_reports_clinical_use_warning():
    from medimg_kaggle.qa.license_audit import CLINICAL_USE_WARNING, classify

    entry = {"id": "synthetic_research_model", "license_flags": ["non_commercial"], "research_only": True,
             "default_enabled": False, "license_weights": "CC BY-NC-SA 4.0 (sintético)",
             "license_source": ["https://example.org/LICENSE"], "license_verified": "2026-11-01"}
    info = classify(entry)
    assert info["research_only"] is True and info["clinical_use_warning"] == CLINICAL_USE_WARNING
    assert "no apto para uso clínico" in CLINICAL_USE_WARNING and CLINICAL_USE_WARNING in info["issues"]
    assert info["enabled_by_default"] is False
    plain = classify({**entry, "research_only": False})
    assert plain["research_only"] is False and plain["clinical_use_warning"] is None
    assert CLINICAL_USE_WARNING not in plain["issues"]
    assert classify({k: v for k, v in entry.items() if k != "research_only"})["research_only"] is False
