"""RM (MRI) modules: synthetic volumes + mocked upstream CLIs/models only.

No real patient data, no downloaded weights, no network.
"""

from __future__ import annotations

import importlib.util
import json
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
from medimg_kaggle.adapters.rm_common import MissingSequenceError, find_sequences  # noqa: E402
from medimg_kaggle.adapters.rm_prostate import summarize_detection_map  # noqa: E402
from medimg_kaggle.adapters.rm_synthseg import read_synthseg_csv  # noqa: E402
from medimg_kaggle.catalog import get_model  # noqa: E402
from medimg_kaggle.modules import get_module, registered_implementations, run_module  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RM_MODULES = ["rm_synthseg_volumetry", "rm_brain_tumor", "rm_prostate_pirads", "rm_ms_lesions"]


def _save(path: Path, data, zooms=(1.0, 1.0, 1.0)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([*zooms, 1.0])
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine), str(path))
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
        assert entry["license_sources"], model_id
        assert all(u.startswith("https://") for u in entry["license_sources"])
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
        _save(Path(out["--o"]), np.zeros((4, 4, 4)))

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


def _brats_study(root: Path, shape=(8, 8, 8)) -> Path:
    rng = np.random.default_rng(0)
    for name in ["t1c", "t1", "t2", "flair"]:
        data = rng.normal(100, 10, shape)
        data[0] = 0  # background outside the "brain"
        _save(root / f"case_{name}.nii.gz", data)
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
    seg = nib.load(res["segmentation_path"])
    assert set(np.unique(seg.get_fdata()).astype(int).tolist()) == {0, 1, 2, 4}
    assert res["issues"][0]["type"] == "tumor_detected"


def test_brain_tumor_nnunet_backend_mocked(tmp_path, monkeypatch):
    study = _brats_study(tmp_path / "study")

    def side_effect(cmd):
        out_dir = Path(cmd[cmd.index("-o") + 1])
        seg = np.zeros((8, 8, 8))
        seg[1:3, 1:3, 1:3] = 1  # edema 8
        seg[4, 4, 4] = 3  # enhancing 1
        _save(out_dir / "case.nii.gz", seg)

    calls = _fake_run(monkeypatch, side_effect)
    res = run_module("rm_brain_tumor", study, output_dir=tmp_path / "out", backend="nnunet",
                     nnunet_dataset="Dataset137_BraTS2021", nnunet_results=str(tmp_path / "res"), nnunet_folds=[0])
    cmd = calls[0]["cmd"]
    assert cmd[0] == "nnUNetv2_predict" and cmd[cmd.index("-d") + 1] == "Dataset137_BraTS2021"
    assert calls[0]["env"]["nnUNet_results"] == str(tmp_path / "res")
    in_dir = Path(cmd[cmd.index("-i") + 1])
    assert sorted(p.name for p in in_dir.iterdir()) == [f"case_{i:04d}.nii.gz" for i in range(4)]
    assert res["volumes_cm3"] == {"enhancing_tumor": 0.001, "necrosis_non_enhancing": 0.0, "edema": 0.008,
                                  "tumor_core": 0.001, "whole_tumor": 0.009}


def test_brain_tumor_nnunet_requires_model(tmp_path):
    study = _brats_study(tmp_path / "study")
    with pytest.raises(ValueError, match="nnunet_results"):
        BrainTumorAdapter().run(study, tmp_path / "out", backend="nnunet")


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


def test_prostate_requires_noncommercial_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("MEDIMG_ACCEPT_NONCOMMERCIAL", raising=False)
    study = _prostate_study(tmp_path / "study")
    with pytest.raises(PermissionError, match="non-commercial"):
        run_module("rm_prostate_pirads", study, output_dir=tmp_path / "out", predict_fn=_softmax_fn)


def test_prostate_module_with_mock_softmax(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDIMG_ACCEPT_NONCOMMERCIAL", "1")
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


def test_ms_lesions_module_mocked_lst(tmp_path, monkeypatch):
    study = tmp_path / "study"
    _save(study / "t1w.nii.gz", np.zeros((10, 10, 10)))
    _save(study / "flair.nii.gz", np.zeros((10, 10, 10)))

    def side_effect(cmd):
        out = Path(cmd[cmd.index("--output") + 1])
        seg = np.zeros((10, 10, 10))
        seg[1:3, 1:3, 1:3] = 1  # 8 vox
        seg[6:9, 6:9, 6:9] = 1  # 27 vox
        seg[5, 0, 9] = 1  # 1 vox
        _save(out / "space-flair_seg-lst.nii.gz", seg)
        ann = seg.copy()
        ann[6:9, 6:9, 6:9] = 4
        ann[5, 0, 9] = 2
        _save(out / "space-flair_desc-annotated_seg-lst.nii.gz", ann)
        (out / "annotated_lesion_stats.csv").write_text(
            "Region,Num_Lesions,Num_Vox,Lesion_Volume\nPeriventricular,1,8,8.0\n")

    calls = _fake_run(monkeypatch, side_effect)
    res = run_module("rm_ms_lesions", study, output_dir=tmp_path / "out", device="cpu", prior_lesion_count=2)
    cmd = calls[0]["cmd"]
    assert cmd[0] == "lst" and cmd[cmd.index("--device") + 1] == "cpu"
    assert cmd[cmd.index("--t1") + 1].endswith("t1w.nii.gz")
    assert cmd[cmd.index("--flair") + 1].endswith("flair.nii.gz")
    assert res["lesion_count"] == 3 and res["total_volume_ml"] == 0.036
    assert res["by_location"] == {"periventricular": 1, "juxtacortical": 1, "subcortical": 0, "infratentorial": 1}
    assert res["metadata"]["upstream_annotated_stats"]["periventricular"]["Num_Lesions"] == 1.0
    assert res["issues"][0]["type"] == "lesion_count_increase"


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
