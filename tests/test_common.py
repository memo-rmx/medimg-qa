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


def _by(findings, **kw):
    return [f for f in findings if all(f.get(k) == v for k, v in kw.items())]


def test_prior_comparison_classifies_findings():
    r = prior_comparison.compare(CURRENT, PRIOR)
    f = r["findings"]
    n1 = _by(f, id="n1")[0]
    assert n1["status"] == "increased" and n1["matched_by"] == "id"
    assert n1["volume_doubling_time_days"] == pytest.approx(181.0, abs=0.1)  # 181 days, volume x2
    assert _by(f, location="LII")[0]["status"] == "stable"  # +0.5 mm < 2 mm
    centroid = [x for x in f if str(x.get("matched_by", "")).startswith("centroid")]
    assert len(centroid) == 1 and centroid[0]["status"] == "stable"
    assert _by(f, location="LM")[0]["status"] == "new"
    assert _by(f, label="effusion")[0]["status"] == "resolved"
    assert r["interval_days"] == 181
    assert r["summary"] == {"increased": 1, "stable": 2, "new": 1, "resolved": 1}
    assert r["measurements"]["liver_cm3"]["status"] == "stable"
    assert r["measurements"]["spleen_cm3"]["status"] == "increased"
    assert any("new finding" in i for i in r["issues"])
    assert any("increased" in i for i in r["issues"])


def test_prior_comparison_consistency_issues_and_thresholds():
    r = prior_comparison.compare({"study_date": "20240101", "modality": "MR"}, {"study_date": "2024-06-01", "modality": "CT"})
    assert any("after the current" in i for i in r["issues"])
    assert any("modality differs" in i for i in r["issues"])
    loose = prior_comparison.compare(CURRENT, PRIOR, size_rel_threshold=0.9)
    assert _by(loose["findings"], id="n1")[0]["status"] == "stable"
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
    assert _by(r2["findings"], id="n1")[0]["status"] == "stable"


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
                                 "license_source": ["https://example.org/LICENSE"]})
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
        for dep in m["restricted_models"]:
            assert ids[dep]["status"] == "restricted" and not m["enabled_by_default"]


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
