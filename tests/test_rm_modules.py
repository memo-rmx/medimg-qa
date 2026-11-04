"""RM (MRI) modules: synthetic volumes + mocked upstream CLIs/models only.

No real patient data, no downloaded weights, no network.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")
pytest.importorskip("scipy")

from medimg_kaggle.adapters import (  # noqa: E402
    BrainTumorAdapter,
    LstAiAdapter,
    PicaiBaselineAdapter,
    SynthSegAdapter,
    get_adapter,
)
from medimg_kaggle.adapters import rm_common  # noqa: E402
from medimg_kaggle.adapters.rm_brain_tumor import (  # noqa: E402
    channels_to_brats_labels,
    normalize_nonzero_channelwise,
)
from medimg_kaggle.adapters.rm_brain_tumor import PreprocessingError  # noqa: E402
from medimg_kaggle.adapters.rm_common import (  # noqa: E402
    MissingSequenceError,
    SpatialMismatchError,
    StudyMismatchError,
    UnsupportedFormatError,
    find_sequences,
    read_geometry,
)
from medimg_kaggle.adapters.rm_prostate import summarize_detection_map  # noqa: E402
from medimg_kaggle.adapters.rm_synthseg import read_synthseg_csv  # noqa: E402
from medimg_kaggle.catalog import get_model  # noqa: E402
from medimg_kaggle.modules import get_module, registered_implementations, run_module  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RM_MODULES = ["rm_synthseg_volumetry", "rm_brain_tumor", "rm_prostate_pirads", "rm_ms_lesions"]


#: Synthetic StudyInstanceUID (2.25 root = UUID-derived; not a real study).
SYNTH_STUDY_UID = "2.25.1234"


def _save(path: Path, data, zooms=(1.0, 1.0, 1.0), affine=None, uid: str | None = SYNTH_STUDY_UID) -> Path:
    """Save a synthetic NIfTI plus (by default) a dcm2niix-style JSON sidecar with a synthetic UID.

    Pass ``uid=None`` to emulate anonymised inputs without sidecar.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([*zooms, 1.0]) if affine is None else np.asarray(affine, dtype=float)
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine), str(path))
    if uid is not None:
        rm_common._sidecar(path).write_text(json.dumps({"StudyInstanceUID": uid}))
    return path


def _fake_run(monkeypatch, side_effect):
    calls = []

    def fake(cmd, env=None, cwd=None):
        calls.append({"cmd": list(cmd), "env": dict(env or {})})
        side_effect(list(cmd))
        return "ok"

    for mod in ("rm_synthseg", "rm_brain_tumor", "rm_prostate", "rm_ms_lesions"):
        monkeypatch.setattr(f"medimg_kaggle.adapters.{mod}.run_command", fake)
    return calls


# --- registry / catalog -----------------------------------------------------


def test_rm_modules_implemented_and_registered():
    for mid in RM_MODULES:
        assert get_module(mid)["status"] == "implemented"
        assert mid in registered_implementations()
        for model_id in get_module(mid)["models"]:
            get_model(model_id)  # every referenced model id exists


def test_rm_adapters_are_real():
    assert isinstance(get_adapter("synthseg"), SynthSegAdapter)
    assert isinstance(get_adapter("brats_mri_segmentation"), BrainTumorAdapter)
    assert isinstance(get_adapter("picai_baseline"), PicaiBaselineAdapter)
    assert isinstance(get_adapter("ms_lesion_seg"), LstAiAdapter)


def test_rm_catalog_licenses_have_sources():
    for model_id in ["synthseg", "brats_mri_segmentation", "picai_baseline", "ms_lesion_seg"]:
        entry = get_model(model_id)
        # Same convention as common.yaml: license_source (str | list of URLs) + license_verified.
        src = entry["license_source"]
        urls = [src] if isinstance(src, str) else list(src)
        assert urls and all(u.startswith("https://") for u in urls), model_id
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(entry["license_verified"])), model_id
        assert "license_sources" not in entry
    assert "non_commercial" in get_model("picai_baseline")["license_flags"]


# --- sequence discovery -------------------------------------------------------


def test_find_sequences_token_matching(tmp_path):
    for name in ["sub_t1.nii.gz", "sub_t1ce.nii.gz", "sub_t2.nii.gz", "sub_flair.nii.gz"]:
        (tmp_path / name).write_bytes(b"x")
    seqs = find_sequences(tmp_path, {"t1c": ["t1c", "t1ce"], "t1": ["t1"], "t2": ["t2"], "flair": ["flair"]})
    assert seqs["t1"].name == "sub_t1.nii.gz"
    assert seqs["t1c"].name == "sub_t1ce.nii.gz"


def test_find_sequences_missing(tmp_path):
    (tmp_path / "t2w.nii.gz").write_bytes(b"x")
    with pytest.raises(MissingSequenceError, match="adc"):
        find_sequences(tmp_path, {"t2w": ["t2w"], "adc": ["adc"]})


# --- SynthSeg -----------------------------------------------------------------


VOL_CSV = (
    "subject,total intracranial,left hippocampus,right hippocampus,left lateral ventricle,right lateral ventricle\n"
    "t1,1500000,4000,3000,10000,10500\n"
)
QC_CSV = "subject,general white matter,general grey matter,general csf\nt1,0.9,0.5,0.8\n"


def test_read_synthseg_csv(tmp_path):
    p = tmp_path / "v.csv"
    p.write_text(VOL_CSV)
    vols = read_synthseg_csv(p)
    assert vols["total intracranial"] == 1500000.0
    assert "subject" not in vols


def test_synthseg_volumetry_module(tmp_path, monkeypatch):
    t1 = _save(tmp_path / "study" / "t1.nii.gz", np.zeros((4, 4, 4)))

    def side_effect(cmd):
        out = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith("--")}
        Path(out["--vol"]).write_text(VOL_CSV)
        Path(out["--qc"]).write_text(QC_CSV)
        _save(Path(out["--o"]), np.zeros((4, 4, 4)), uid=None)

    calls = _fake_run(monkeypatch, side_effect)
    res = run_module("rm_synthseg_volumetry", tmp_path / "study", output_dir=tmp_path / "out",
                     backend="freesurfer", device="cpu")
    cmd = calls[0]["cmd"]
    assert cmd[0] == "mri_synthseg" and "--robust" in cmd and "--cpu" in cmd
    assert cmd[cmd.index("--i") + 1] == str(t1)
    assert res["icv_cm3"] == 1500.0
    assert res["volumes_cm3"]["left hippocampus"] == 4.0
    assert res["percent_icv"]["left hippocampus"] == pytest.approx(0.267, abs=1e-3)
    types = {i["type"] for i in res["issues"]}
    assert "segmentation_qc_low" in types  # grey matter QC 0.5 < 0.65
    asym = [i for i in res["issues"] if i["type"] == "volume_asymmetry"]
    assert [i["structure"] for i in asym] == ["hippocampus"]  # 28.6% > 15%; ventricles 4.9% not
    assert res["review_required"] is True
    assert res["outputs"] == {"segmentation": "synthseg.nii.gz"}
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["synthseg.nii.gz"]  # no CSVs


def test_synthseg_repo_backend_requires_path(tmp_path, monkeypatch):
    monkeypatch.delenv("SYNTHSEG_REPO", raising=False)
    _save(tmp_path / "t1.nii.gz", np.zeros((2, 2, 2)))
    with pytest.raises(RuntimeError, match="SynthSeg not found"):
        SynthSegAdapter().run(tmp_path / "t1.nii.gz", tmp_path / "out", backend="repo")
    cmd = SynthSegAdapter().build_command(Path("i"), Path("o"), Path("v"), Path("q"), backend="repo",
                                          synthseg_repo="/opt/SynthSeg", robust=False, parc=True)
    assert cmd[1].endswith("scripts/commands/SynthSeg_predict.py")
    assert "--parc" in cmd and "--robust" not in cmd


# --- Brain tumor ----------------------------------------------------------------


def _brats_study(root: Path, shape=(8, 8, 8), affines=None, zooms=(1.0, 1.0, 1.0), stripped=True,
                 suffix=".nii.gz") -> Path:
    """Synthetic BraTS-like case: zero background around a 'brain' block."""
    rng = np.random.default_rng(0)
    for name in ["t1c", "t1", "t2", "flair"]:
        data = rng.normal(100, 10, shape)
        if stripped:
            mask = np.zeros(shape, bool)
            mask[1:7, 1:7, 1:7] = True  # 216/512 voxels -> 58 % background
            data[~mask] = 0
        aff = (affines or {}).get(name)
        _save(root / f"case_{name}{suffix}", data, zooms=zooms, affine=aff)
    return root


def test_normalize_nonzero_channelwise():
    img = np.zeros((2, 3, 3, 3), dtype=np.float32)
    img[0, 1:] = np.arange(18).reshape(2, 3, 3)
    out = normalize_nonzero_channelwise(img)
    nz = out[0][img[0] != 0]
    assert abs(nz.mean()) < 1e-5 and abs(nz.std() - 1) < 1e-5
    assert (out[0][img[0] == 0] == 0).all() and (out[1] == 0).all()


def test_channels_to_brats_labels_mapping():
    probs = np.zeros((3, 1, 1, 4))
    probs[1, ..., 0] = 0.9  # WT only -> 2
    probs[:2, ..., 1] = 0.9  # TC (+WT) -> 1
    probs[:, ..., 2] = 0.9  # ET -> 4
    assert channels_to_brats_labels(probs).ravel().tolist() == [2, 1, 4, 0]


def test_brain_tumor_module_monai_with_mock_model(tmp_path):
    study = _brats_study(tmp_path / "study")
    seen = {}

    def predict_fn(image):
        seen["shape"] = image.shape
        probs = np.zeros((3, *image.shape[1:]), dtype=np.float32)
        probs[1, 2:6, 2:6, 2:6] = 1  # WT 64 voxels
        probs[0, 3:5, 3:5, 3:5] = 1  # TC 8 voxels
        probs[2, 3, 3, 3] = 1  # ET 1 voxel
        return probs

    res = run_module("rm_brain_tumor", study, output_dir=tmp_path / "out", predict_fn=predict_fn)
    assert seen["shape"] == (4, 8, 8, 8)
    vols = res["volumes_cm3"]
    assert vols["whole_tumor"] == 0.064 and vols["tumor_core"] == 0.008 and vols["enhancing_tumor"] == 0.001
    assert res["metadata"]["spatial_check"] == "passed" and res["metadata"]["preprocessing_warnings"] == []
    seg = nib.load(str(tmp_path / "out" / res["outputs"]["segmentation"]))
    assert set(np.unique(seg.get_fdata()).astype(int).tolist()) == {0, 1, 2, 4}
    assert res["issues"][0]["type"] == "tumor_detected"


def test_brain_tumor_nnunet_backend_mocked(tmp_path, monkeypatch):
    study = _brats_study(tmp_path / "study")

    seen = {}

    def side_effect(cmd):
        in_dir = Path(cmd[cmd.index("-i") + 1])
        seen["inputs"] = sorted(p.name for p in in_dir.iterdir())
        out_dir = Path(cmd[cmd.index("-o") + 1])
        seg = np.zeros((8, 8, 8))
        seg[1:3, 1:3, 1:3] = 1  # edema 8
        seg[4, 4, 4] = 3  # enhancing 1
        _save(out_dir / "case.nii.gz", seg, uid=None)

    calls = _fake_run(monkeypatch, side_effect)
    res = run_module("rm_brain_tumor", study, output_dir=tmp_path / "out", backend="nnunet",
                     nnunet_dataset="Dataset137_BraTS2021", nnunet_results=str(tmp_path / "res"), nnunet_folds=[0])
    cmd = calls[0]["cmd"]
    assert cmd[0] == "nnUNetv2_predict" and cmd[cmd.index("-d") + 1] == "Dataset137_BraTS2021"
    assert calls[0]["env"]["nnUNet_results"] == str(tmp_path / "res")
    assert seen["inputs"] == [f"case_{i:04d}.nii.gz" for i in range(4)]
    assert not Path(cmd[cmd.index("-i") + 1]).exists()  # intermediates removed
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["brain_tumor_seg.nii.gz"]
    assert res["volumes_cm3"] == {"enhancing_tumor": 0.001, "necrosis_non_enhancing": 0.0, "edema": 0.008,
                                  "tumor_core": 0.001, "whole_tumor": 0.009}


def _nnunet_with_pred_affine(tmp_path, monkeypatch, pred_affine, shape=(8, 8, 8)):
    study = _brats_study(tmp_path / "study")

    def side_effect(cmd):
        seg = np.zeros(shape)
        seg[1:3, 1:3, 1:3] = 1
        _save(Path(cmd[cmd.index("-o") + 1]) / "case.nii.gz", seg, affine=pred_affine, uid=None)

    _fake_run(monkeypatch, side_effect)
    return run_module("rm_brain_tumor", study, output_dir=tmp_path / "out", backend="nnunet",
                      nnunet_dataset="Dataset137_BraTS2021", nnunet_results=str(tmp_path / "res"))


@pytest.mark.parametrize("pred_affine,match", [
    (np.array([[1, 0, 0, 5.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]), "origin shifted"),
    (np.diag([-1.0, 1.0, 1.0, 1.0]), "orientation"),
    (np.diag([2.0, 2.0, 2.0, 1.0]), "spacing"),
])
def test_brain_tumor_nnunet_rejects_prediction_with_other_affine(tmp_path, monkeypatch, pred_affine, match):
    with pytest.raises(SpatialMismatchError, match=f"prediction affine does not match.*{match}") as exc:
        _nnunet_with_pred_affine(tmp_path, monkeypatch, pred_affine)
    assert str(tmp_path) not in str(exc.value) and "nnunet_output" not in str(exc.value)
    assert not (tmp_path / "out" / "brain_tumor_seg.nii.gz").exists()


def test_brain_tumor_nnunet_rejects_prediction_with_other_shape(tmp_path, monkeypatch):
    with pytest.raises(SpatialMismatchError, match="prediction shape"):
        _nnunet_with_pred_affine(tmp_path, monkeypatch, None, shape=(8, 8, 6))


def test_brain_tumor_nnunet_keeps_prediction_affine(tmp_path, monkeypatch):
    # same grid within tolerance (0.2 mm < 0.5 mm): accepted, and the saved
    # segmentation carries the prediction's OWN affine, not the reference's.
    pred_affine = np.eye(4)
    pred_affine[:3, 3] = [0.2, 0.0, 0.0]
    res = _nnunet_with_pred_affine(tmp_path, monkeypatch, pred_affine)
    assert res["volumes_cm3"]["edema"] == 0.008
    saved = nib.load(str(tmp_path / "out" / "brain_tumor_seg.nii.gz"))
    assert np.allclose(saved.affine, pred_affine) and not np.allclose(saved.affine, np.eye(4))


def test_brain_tumor_nnunet_same_affine_ok(tmp_path, monkeypatch):
    res = _nnunet_with_pred_affine(tmp_path, monkeypatch, np.eye(4))
    assert res["metadata"]["spatial_check"] == "passed"
    assert np.allclose(nib.load(str(tmp_path / "out" / "brain_tumor_seg.nii.gz")).affine, np.eye(4))


def test_check_prediction_geometry_unit():
    from medimg_kaggle.adapters.rm_brain_tumor import check_prediction_geometry

    check_prediction_geometry((4, 4, 4), np.eye(4), (4, 4, 4), np.eye(4))
    bad = np.eye(4)
    bad[0, 3] = 3.0
    with pytest.raises(SpatialMismatchError, match="affine"):
        check_prediction_geometry((4, 4, 4), bad, (4, 4, 4), np.eye(4))
    with pytest.raises(SpatialMismatchError, match="valid 4x4 affine"):
        check_prediction_geometry((4, 4, 4), np.full((4, 4), np.nan), (4, 4, 4), np.eye(4))


def test_brain_tumor_nnunet_requires_model(tmp_path):
    study = _brats_study(tmp_path / "study")
    with pytest.raises(ValueError, match="nnunet_results"):
        BrainTumorAdapter().run(study, tmp_path / "out", backend="nnunet")
    assert not (tmp_path / "out").exists()


# --- Prostate (PI-CAI) --------------------------------------------------------


def _prostate_study(root: Path) -> Path:
    for name in ["t2w", "adc", "hbv"]:
        _save(root / f"pt_{name}.nii.gz", np.zeros((4, 8, 8)))
    return root


def _softmax_fn(seqs):
    sm = np.zeros((4, 8, 8), dtype=np.float32)
    sm[1:3, 1:3, 1:3] = 0.8  # 8-voxel lesion
    sm[2, 6, 6] = 0.3  # weak blob
    return sm, (0.5, 0.5, 3.0)


def test_prostate_runs_without_noncommercial_opt_in(tmp_path, monkeypatch):
    """Licencias solo informativas: sin accept_noncommercial ni MEDIMG_ACCEPT_NONCOMMERCIAL corre igual."""
    monkeypatch.delenv("MEDIMG_ACCEPT_NONCOMMERCIAL", raising=False)
    study = _prostate_study(tmp_path / "study")
    res = run_module("rm_prostate_pirads", study, output_dir=tmp_path / "out", predict_fn=_softmax_fn,
                     threshold=0.2)
    assert res["case_likelihood"] == pytest.approx(0.8)
    assert "non-commercial" in json.dumps(res)  # el término queda registrado (license_note)
    monkeypatch.setenv("MEDIMG_ACCEPT_NONCOMMERCIAL", "0")
    again = run_module("rm_prostate_pirads", study, output_dir=tmp_path / "out2", predict_fn=_softmax_fn,
                       threshold=0.2, accept_noncommercial=False)
    assert again["case_likelihood"] == res["case_likelihood"]


def test_prostate_module_with_mock_softmax(tmp_path, monkeypatch):
    study = _prostate_study(tmp_path / "study")
    res = run_module("rm_prostate_pirads", study, output_dir=tmp_path / "out", predict_fn=_softmax_fn,
                     threshold=0.2)
    assert res["case_likelihood"] == pytest.approx(0.8)
    assert len(res["lesions"]) == 2
    top = res["lesions"][0]
    assert top["likelihood"] == pytest.approx(0.8) and top["volume_cm3"] == pytest.approx(0.006)
    assert [i["lesion_id"] for i in res["issues"]] == [top["lesion_id"]]  # only >= 0.5
    assert "PI-RADS" in res["note"]


def test_summarize_detection_map():
    dmap = np.zeros((3, 3, 3))
    dmap[0, 0, 0] = 0.4
    dmap[2, 2, 2] = 0.9
    lesions = summarize_detection_map(dmap, (1, 1, 1))
    assert [round(les["likelihood"], 1) for les in lesions] == [0.9, 0.4]


def test_prostate_nnunet_command():
    cmd = PicaiBaselineAdapter().build_command(Path("in"), Path("out"), {})
    assert cmd[:3] == ["nnUNet_predict", "-t", "Task2203_picai_baseline"]
    assert "--save_npz" in cmd and cmd[cmd.index("-chk") + 1] == "model_best"
    assert cmd[cmd.index("-f") + 1: cmd.index("-f") + 6] == ["0", "1", "2", "3", "4"]


# --- MS lesions (LST-AI) ------------------------------------------------------


def _ms_study(tmp_path, monkeypatch):
    """Synthetic T1w/FLAIR study + mocked LST-AI writing a 3-lesion mask."""
    study = tmp_path / "study"
    _save(study / "t1w.nii.gz", np.zeros((10, 10, 10)))
    _save(study / "flair.nii.gz", np.zeros((10, 10, 10)))

    def side_effect(cmd):
        out = Path(cmd[cmd.index("--output") + 1])
        seg = np.zeros((10, 10, 10))
        seg[1:3, 1:3, 1:3] = 1  # 8 vox
        seg[6:9, 6:9, 6:9] = 1  # 27 vox
        seg[5, 0, 9] = 1  # 1 vox
        _save(out / "space-flair_seg-lst.nii.gz", seg, uid=None)
        ann = seg.copy()
        ann[6:9, 6:9, 6:9] = 4
        ann[5, 0, 9] = 2
        _save(out / "space-flair_desc-annotated_seg-lst.nii.gz", ann, uid=None)
        (out / "annotated_lesion_stats.csv").write_text(
            "Region,Num_Lesions,Num_Vox,Lesion_Volume\nPeriventricular,1,8,8.0\n")

    return study, _fake_run(monkeypatch, side_effect)


PT = {"patient_pseudo_id": "pt-3f9a1c", "study_pseudo_id": "st-81c2aa"}
PT_PRIOR = {"patient_pseudo_id": "pt-3f9a1c", "study_pseudo_id": "st-0b7e44"}


def test_ms_lesions_module_mocked_lst(tmp_path, monkeypatch):
    study, calls = _ms_study(tmp_path, monkeypatch)
    res = run_module("rm_ms_lesions", study, output_dir=tmp_path / "out", device="cpu", prior_lesion_count=2,
                     identity=PT, prior_identity=PT_PRIOR)
    cmd = calls[0]["cmd"]
    assert cmd[0] == "lst" and cmd[cmd.index("--device") + 1] == "cpu"
    assert cmd[cmd.index("--t1") + 1].endswith("t1w.nii.gz")
    assert cmd[cmd.index("--flair") + 1].endswith("flair.nii.gz")
    assert res["lesion_count"] == 3 and res["total_volume_ml"] == 0.036
    assert res["by_location"] == {"periventricular": 1, "juxtacortical": 1, "subcortical": 0, "infratentorial": 1}
    assert res["metadata"]["upstream_annotated_stats"]["periventricular"]["Num_Lesions"] == 1.0
    assert res["issues"][0]["type"] == "lesion_count_increase"
    assert res["prior_comparison"] == {"status": "computed", "identity": "verified",
                                       "prior_lesion_count": 2, "lesion_count_change": 1}


@pytest.mark.parametrize("identity,prior_identity,reason", [
    (PT, None, "missing identity block for the prior"),
    (None, PT_PRIOR, "missing identity block for the current"),
    (PT, {"study_pseudo_id": "st-0b7e44"}, "prior identity lacks patient_pseudo_id"),
    (PT, {"patient_pseudo_id": "pt-ffff00", "study_pseudo_id": "st-0b7e44"}, "different patient"),
    (PT, {"patient_pseudo_id": "pt-3f9a1c", "study_pseudo_id": "st-81c2aa"}, "same study"),
    (PT, {"patient_pseudo_id": "pt-3f9a1c", "study_pseudo_id": "1.2.840.10008.99.1"}, "clear-text DICOM UID"),
    ({"patient_pseudo_id": "1.2.3.4", "study_pseudo_id": "st-81c2aa"}, PT_PRIOR, "clear-text DICOM UID"),
])
def test_ms_prior_lesion_count_requires_verified_identity(tmp_path, monkeypatch, identity, prior_identity, reason):
    study, _ = _ms_study(tmp_path, monkeypatch)
    opts = {"prior_lesion_count": 2}
    if identity is not None:
        opts["identity"] = identity
    if prior_identity is not None:
        opts["prior_identity"] = prior_identity
    res = run_module("rm_ms_lesions", study, output_dir=tmp_path / "out", device="cpu", **opts)
    comp = res["prior_comparison"]
    assert comp["status"] == "rejected" and reason in comp["reason"]
    assert "lesion_count_change" not in comp and "prior_lesion_count" not in comp
    types = [i["type"] for i in res["issues"]]
    assert types == ["prior_comparison_rejected"] and "lesion_count_increase" not in types
    text = json.dumps(res)
    for block in (identity, prior_identity):
        for value in (block or {}).values():
            assert value not in text  # identifiers are never echoed
    assert res["lesion_count"] == 3  # current-study results are still reported


def test_ms_without_prior_has_no_comparison(tmp_path, monkeypatch):
    study, _ = _ms_study(tmp_path, monkeypatch)
    res = run_module("rm_ms_lesions", study, output_dir=tmp_path / "out", device="cpu")
    assert res["prior_comparison"] is None and res["issues"] == []


def test_check_prior_identity_rules():
    check = rm_common.check_prior_identity
    assert check(PT, PT_PRIOR) == {"status": "verified"}
    assert check(PT, PT)["status"] == "rejected"
    assert check(PT, "pt-3f9a1c")["status"] == "rejected"
    assert rm_common.looks_like_dicom_uid("1.2.840.113619.2") and not rm_common.looks_like_dicom_uid("st-81c2")


def test_lesion_summary_min_volume():
    from medimg_kaggle.adapters.rm_ms_lesions import lesion_summary

    mask = np.zeros((6, 6, 6))
    mask[0, 0, 0] = 1
    mask[3:5, 3:5, 3:5] = 1
    out = lesion_summary(mask, (1, 1, 1), min_volume_mm3=3)
    assert out["lesion_count"] == 1 and out["lesion_volumes_mm3"] == [8.0]


def test_connected_components_connectivity():
    mask = np.zeros((3, 3, 3), bool)
    mask[0, 0, 0] = mask[1, 1, 1] = True  # diagonal neighbours
    assert rm_common.connected_components(mask, 26)[1] == 1
    assert rm_common.connected_components(mask, 6)[1] == 2


# --- Kaggle runner: study-directory discovery ---------------------------------


def test_runner_groups_rm_study_dirs(tmp_path, monkeypatch):
    for case in ["p1", "p2"]:
        _brats_study(tmp_path / "input" / "ds" / case)

    monkeypatch.setenv("MEDIMG_MODULE_ID", "rm_brain_tumor")
    monkeypatch.setenv("MEDIMG_DATASET", "ds")
    monkeypatch.setenv("MEDIMG_SKIP_PIP", "1")
    spec = importlib.util.spec_from_file_location("runner_rm", ROOT / "kaggle" / "runner_template.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.KAGGLE_INPUT_ROOT = tmp_path / "input"
    r.KAGGLE_OUTPUT_ROOT = tmp_path / "out"

    seen = []

    def fake_run_module(module_id, input_path, **opts):
        seen.append(Path(input_path).name)
        return {"ok": True}

    import medimg_kaggle.modules as modules

    monkeypatch.setattr(modules, "run_module", fake_run_module)
    assert r.main() == 0
    assert seen == ["p1", "p2"]
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert [run["status"] for run in man["runs"]] == ["ok", "ok"]


# --- Review 3 (Codex): spatial checks, formats, study identity, no paths -----


def _tumor_predict(image):
    probs = np.zeros((3, *image.shape[1:]), dtype=np.float32)
    probs[1, 3:5, 3:5, 3:5] = 1
    return probs


def _shifted(mm, axis=0):
    aff = np.eye(4)
    aff[axis, 3] = mm
    return aff


@pytest.mark.parametrize("shift_mm", [100.0, 300.0])
def test_brats_rejects_shifted_sequence(tmp_path, shift_mm):
    study = _brats_study(tmp_path / "study", affines={"flair": _shifted(shift_mm)})
    with pytest.raises(SpatialMismatchError, match="flair: origin shifted"):
        run_module("rm_brain_tumor", study, output_dir=tmp_path / "out", predict_fn=_tumor_predict)
    assert not (tmp_path / "out" / "brain_tumor_seg.nii.gz").exists()


def test_brats_rejects_orientation_spacing_and_shape_mismatch(tmp_path):
    flipped = np.diag([-1.0, 1.0, 1.0, 1.0])
    flipped[0, 3] = 7.0  # same physical extent, but LAS vs RAS axes
    study = _brats_study(tmp_path / "a", affines={"t2": flipped})
    with pytest.raises(SpatialMismatchError, match="t2: orientation LAS != t1c RAS"):
        BrainTumorAdapter().run(study, tmp_path / "out", predict_fn=_tumor_predict)

    study = _brats_study(tmp_path / "b", affines={"t1": np.diag([1.0, 1.0, 1.2, 1.0])})
    with pytest.raises(SpatialMismatchError, match="t1: spacing"):
        BrainTumorAdapter().run(study, tmp_path / "out", predict_fn=_tumor_predict)

    study = _brats_study(tmp_path / "c")
    _save(study / "case_t2.nii.gz", np.zeros((8, 8, 6)))
    with pytest.raises(SpatialMismatchError, match="t2: shape"):
        BrainTumorAdapter().run(study, tmp_path / "out", predict_fn=_tumor_predict)


def test_brats_accepts_sub_tolerance_offset(tmp_path):
    study = _brats_study(tmp_path / "study", affines={"flair": _shifted(0.2)})
    res = run_module("rm_brain_tumor", study, output_dir=tmp_path / "out", predict_fn=_tumor_predict)
    assert res["metadata"]["spatial_check"] == "passed"


def test_brats_preprocessing_requirements(tmp_path):
    study = _brats_study(tmp_path / "a", zooms=(2.0, 2.0, 2.0))
    with pytest.raises(PreprocessingError, match="not 1 mm isotropic"):
        BrainTumorAdapter().run(study, tmp_path / "out", predict_fn=_tumor_predict)

    study = _brats_study(tmp_path / "b", stripped=False)
    with pytest.raises(PreprocessingError, match="not skull-stripped"):
        BrainTumorAdapter().run(study, tmp_path / "out", predict_fn=_tumor_predict)

    res = run_module("rm_brain_tumor", study, output_dir=tmp_path / "out2", predict_fn=_tumor_predict,
                     allow_non_brats=True)
    assert len(res["metadata"]["preprocessing_warnings"]) == 4  # one per channel


def test_brats_converts_mha_with_simpleitk(tmp_path):
    pytest.importorskip("SimpleITK")
    import SimpleITK as sitk

    nifti = _brats_study(tmp_path / "nifti")
    study = tmp_path / "mha"
    study.mkdir()
    for f in nifti.glob("*.nii.gz"):
        sitk.WriteImage(sitk.ReadImage(str(f)), str(study / f.name.replace(".nii.gz", ".mha")))
    for f in nifti.glob("*.json"):
        shutil.copyfile(f, study / f.name)
    # geometry read from the .mha header (LPS) must equal the NIfTI (RAS) affine
    aff_mha, shape_mha = read_geometry(study / "case_t1.mha")
    aff_nii, shape_nii = read_geometry(nifti / "case_t1.nii.gz")
    assert shape_mha == shape_nii and np.allclose(aff_mha, aff_nii, atol=1e-4)

    res = run_module("rm_brain_tumor", study, output_dir=tmp_path / "out", predict_fn=_tumor_predict)
    assert res["metadata"]["input_formats"] == [".mha"]
    assert res["metadata"]["converted_to_nifti"] == ["flair", "t1", "t1c", "t2"]
    assert res["volumes_cm3"]["whole_tumor"] == 0.008


@pytest.mark.parametrize("suffix", [".nrrd", ".mhd"])
def test_unsupported_format_without_simpleitk(tmp_path, monkeypatch, suffix):
    monkeypatch.setitem(sys.modules, "SimpleITK", None)  # import SimpleITK -> ImportError
    study = tmp_path / "study"
    study.mkdir()
    for name in ["t1c", "t1", "t2", "flair"]:
        (study / f"case_{name}{suffix}").write_bytes(b"x")
    with pytest.raises(UnsupportedFormatError, match="Install SimpleITK"):
        BrainTumorAdapter().run(study, tmp_path / "out", predict_fn=_tumor_predict)
    (study / "brain.nrrd").write_bytes(b"x")
    with pytest.raises(UnsupportedFormatError, match="not supported by this backend"):
        SynthSegAdapter().run(study / "brain.nrrd", tmp_path / "out", backend="freesurfer")


def test_lst_converts_plain_nii_to_gz(tmp_path, monkeypatch):
    study = tmp_path / "study"
    _save(study / "t1w.nii", np.zeros((6, 6, 6)))
    _save(study / "flair.nii.gz", np.zeros((6, 6, 6)))
    seen = {}

    def side_effect(cmd):
        t1 = Path(cmd[cmd.index("--t1") + 1])
        seen["t1"] = (t1.name, t1.exists(), t1.parent == study)
        seen["flair_is_original"] = Path(cmd[cmd.index("--flair") + 1]) == study / "flair.nii.gz"
        _save(Path(cmd[cmd.index("--output") + 1]) / "space-flair_seg-lst.nii.gz", np.zeros((6, 6, 6)), uid=None)

    _fake_run(monkeypatch, side_effect)
    res = run_module("rm_ms_lesions", study, output_dir=tmp_path / "out", device="cpu")
    assert seen["t1"] == ("t1.nii.gz", True, False) and seen["flair_is_original"]
    assert res["metadata"]["converted_to_nifti"] == ["t1"] and res["lesion_count"] == 0


def test_sequences_are_not_mixed_across_subfolders(tmp_path):
    study = tmp_path / "study"
    for name in ["t1c", "t1", "t2"]:
        _save(study / f"case_{name}.nii.gz", np.zeros((2, 2, 2)))
    _save(study / "other_study" / "case_flair.nii.gz", np.zeros((2, 2, 2)))
    with pytest.raises(MissingSequenceError, match="other_study"):
        BrainTumorAdapter().run(study, tmp_path / "out", predict_fn=_tumor_predict)
    nested_parent = tmp_path / "parent"
    _save(nested_parent / "s1" / "t1.nii.gz", np.zeros((2, 2, 2)))
    with pytest.raises(FileNotFoundError, match="no image directly inside"):
        rm_common.single_image(nested_parent)


def _uid(path: Path, uid: str) -> None:
    sidecar = path.with_name(path.name.replace(".nii.gz", ".json"))
    sidecar.write_text(json.dumps({"StudyInstanceUID": uid, "SeriesDescription": "x"}))


def test_study_instance_uid_mismatch_rejected(tmp_path):
    study = _brats_study(tmp_path / "study")
    for name in ["t1c", "t1", "t2"]:
        _uid(study / f"case_{name}.nii.gz", "1.2.3.4")
    _uid(study / "case_flair.nii.gz", "9.9.9.9")
    with pytest.raises(StudyMismatchError, match="different studies"):
        run_module("rm_brain_tumor", study, output_dir=tmp_path / "out", predict_fn=_tumor_predict)


def test_study_instance_uid_consistent_and_not_leaked(tmp_path):
    study = _brats_study(tmp_path / "study")
    for name in ["t1c", "t1", "t2", "flair"]:
        _uid(study / f"case_{name}.nii.gz", "1.2.3.4.5.6789")
    res = run_module("rm_brain_tumor", study, output_dir=tmp_path / "out", predict_fn=_tumor_predict,
                     require_study_uid=True)
    assert res["metadata"]["study_uid_check"] == "consistent"
    assert "1.2.3.4.5.6789" not in json.dumps(res)


def test_study_instance_uid_partial_warns_or_required_opt_in(tmp_path):
    study = _brats_study(tmp_path / "study")
    for name in ["t1", "t2", "flair"]:
        (study / f"case_{name}.json").unlink()
    _uid(study / "case_t1c.nii.gz", "1.2.3")
    # default: not blocking, flagged as partial with a review issue
    res = run_module("rm_brain_tumor", study, output_dir=tmp_path / "out", predict_fn=_tumor_predict)
    assert res["metadata"]["study_uid_check"] == "partial"
    assert "study_identity_unverified" in [i["type"] for i in res["issues"]]
    # strict mode only on explicit opt-in
    with pytest.raises(StudyMismatchError, match="required but missing"):
        run_module("rm_brain_tumor", study, output_dir=tmp_path / "out", predict_fn=_tumor_predict,
                   require_study_uid=True)


def test_check_same_study_statuses(tmp_path):
    a = _save(tmp_path / "a_t1.nii.gz", np.zeros((2, 2, 2)), uid=None)
    b = _save(tmp_path / "b_flair.nii.gz", np.zeros((2, 2, 2)), uid=None)
    out = rm_common.check_same_study({"t1": a, "flair": b})
    assert out["status"] == "unverified" and out["warning"]
    with pytest.raises(StudyMismatchError, match="required but missing"):
        rm_common.check_same_study({"t1": a, "flair": b}, require=True)
    assert rm_common.require_study_uid({}) is False
    assert rm_common.require_study_uid({"require_study_uid": True}) is True


def _no_uid_study(tmp_path, monkeypatch, module):
    """Multi-sequence synthetic study whose sequences carry no StudyInstanceUID sidecar."""
    if module == "rm_brain_tumor":
        study, opts = _brats_study(tmp_path / "study"), {"predict_fn": _tumor_predict}
    elif module == "rm_prostate_pirads":
        study, opts = _prostate_study(tmp_path / "study"), {"predict_fn": _softmax_fn}
    else:
        study, opts = _ms_study(tmp_path, monkeypatch)[0], {"device": "cpu"}
    for sidecar in study.glob("*.json"):
        sidecar.unlink()
    return study, opts


MULTI_SEQ = ["rm_brain_tumor", "rm_prostate_pirads", "rm_ms_lesions"]


@pytest.mark.parametrize("module", MULTI_SEQ)
def test_multisequence_without_uids_is_unverified_not_blocked(tmp_path, monkeypatch, module):
    study, opts = _no_uid_study(tmp_path, monkeypatch, module)
    res = run_module(module, study, output_dir=tmp_path / "out", **opts)
    assert res["metadata"]["study_uid_check"] == "unverified"
    assert res["metadata"]["study_uid_warning"]
    issue = next(i for i in res["issues"] if i["type"] == "study_identity_unverified")
    assert issue["status"] == "unverified"


@pytest.mark.parametrize("module", MULTI_SEQ)
def test_multisequence_with_different_uids_rejected(tmp_path, monkeypatch, module):
    study, opts = _no_uid_study(tmp_path, monkeypatch, module)
    images = sorted(p for p in study.iterdir() if p.name.endswith(".nii.gz"))
    for i, img in enumerate(images):
        _uid(img, "2.25.111" if i else "2.25.222")
    with pytest.raises(StudyMismatchError, match="different studies"):
        run_module(module, study, output_dir=tmp_path / "out", **opts)


@pytest.mark.parametrize("suffix", [".nii.gz", ".mgz"])
def test_synthseg_single_volume_needs_no_uid(tmp_path, monkeypatch, suffix):
    """Anonymised single volume (NIfTI or MGZ, no JSON sidecar) is processed."""
    study = tmp_path / "study"
    study.mkdir()
    img = study / f"t1{suffix}"
    data = np.zeros((4, 4, 4), dtype=np.float32)
    cls = nib.MGHImage if suffix == ".mgz" else nib.Nifti1Image
    nib.save(cls(data, np.eye(4)), str(img))
    assert not list(study.glob("*.json"))

    def side_effect(cmd):
        out = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith("--")}
        Path(out["--vol"]).write_text(VOL_CSV)
        Path(out["--qc"]).write_text(QC_CSV)
        _save(Path(out["--o"]), np.zeros((4, 4, 4)), uid=None)

    calls = _fake_run(monkeypatch, side_effect)
    res = run_module("rm_synthseg_volumetry", study, output_dir=tmp_path / "out", backend="freesurfer")
    assert calls and res["icv_cm3"] == 1500.0
    assert res["metadata"]["study_uid_check"] == "not_applicable"
    assert res["metadata"]["input_format"] == suffix
    assert "study_identity_unverified" not in [i["type"] for i in res["issues"]]
    # also via a direct file path
    res = run_module("rm_synthseg_volumetry", img, output_dir=tmp_path / "out2", backend="freesurfer")
    assert res["metadata"]["study_uid_check"] == "not_applicable"


def test_prostate_rejects_far_apart_sequences(tmp_path, monkeypatch):
    study = tmp_path / "study"
    _save(study / "pt_t2w.nii.gz", np.zeros((4, 8, 8)))
    _save(study / "pt_adc.nii.gz", np.zeros((2, 4, 4)), zooms=(2.0, 2.0, 2.0))  # other grid, same centre-ish
    _save(study / "pt_hbv.nii.gz", np.zeros((4, 8, 8)), affine=_shifted(200.0, axis=2))
    with pytest.raises(SpatialMismatchError, match="hbv: centre"):
        run_module("rm_prostate_pirads", study, output_dir=tmp_path / "out", predict_fn=_softmax_fn)
    _save(study / "pt_hbv.nii.gz", np.zeros((4, 8, 8)))
    res = run_module("rm_prostate_pirads", study, output_dir=tmp_path / "out", predict_fn=_softmax_fn)
    assert res["metadata"]["spatial_check"] == "passed"


def _assert_no_paths(result, *roots: Path):
    text = json.dumps(result, default=str)
    for root in roots:
        assert str(root) not in text, f"absolute path leaked into results: {root}"
    for marker in ["nnunet_input", "nnunet_output", "lst_temp", "lst_output", "converted/", "volumes.csv", "qc.csv"]:
        assert marker not in text


def test_results_contain_no_paths_or_intermediates(tmp_path, monkeypatch):

    # brain tumor (MONAI mock)
    study = _brats_study(tmp_path / "bt")
    res = run_module("rm_brain_tumor", study, output_dir=tmp_path / "o_bt", predict_fn=_tumor_predict)
    _assert_no_paths(res, tmp_path)
    assert sorted(p.name for p in (tmp_path / "o_bt").iterdir()) == ["brain_tumor_seg.nii.gz"]

    # prostate
    pst = _prostate_study(tmp_path / "pst")
    res = run_module("rm_prostate_pirads", pst, output_dir=tmp_path / "o_pst", predict_fn=_softmax_fn)
    _assert_no_paths(res, tmp_path)
    assert res["outputs"] == {"detection_map": "cspca_detection_map.npy"}
    assert sorted(p.name for p in (tmp_path / "o_pst").iterdir()) == ["cspca_detection_map.npy"]

    # synthseg + LST-AI (mocked CLIs that also write junk into their temp dirs)
    _save(tmp_path / "ss" / "t1.nii.gz", np.zeros((4, 4, 4)))
    _save(tmp_path / "ms" / "t1.nii.gz", np.zeros((4, 4, 4)))
    _save(tmp_path / "ms" / "flair.nii.gz", np.zeros((4, 4, 4)))

    def side_effect(cmd):
        if cmd[0] == "mri_synthseg":
            out = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith("--")}
            Path(out["--vol"]).write_text(VOL_CSV.replace("t1,", f"{out['--i']},"))  # subject = input path
            Path(out["--qc"]).write_text(QC_CSV)
            _save(Path(out["--o"]), np.zeros((4, 4, 4)), uid=None)
        else:
            out = Path(cmd[cmd.index("--output") + 1])
            tmp = Path(cmd[cmd.index("--temp") + 1])
            _save(tmp / "sub-X_ses-Y_space-mni_desc-stripped_T1w.nii.gz", np.zeros((2, 2, 2)), uid=None)
            _save(out / "space-flair_seg-lst.nii.gz", np.zeros((4, 4, 4)), uid=None)

    _fake_run(monkeypatch, side_effect)
    res = run_module("rm_synthseg_volumetry", tmp_path / "ss", output_dir=tmp_path / "o_ss", backend="freesurfer")
    _assert_no_paths(res, tmp_path)
    res = run_module("rm_ms_lesions", tmp_path / "ms", output_dir=tmp_path / "o_ms", device="cpu")
    _assert_no_paths(res, tmp_path)
    assert sorted(p.name for p in (tmp_path / "o_ms").iterdir()) == ["space-flair_seg-lst.nii.gz"]
