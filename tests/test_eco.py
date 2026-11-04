"""ECO (ultrasound) modules: synthetic data and mocked torch/models only.

No real patient data, no network, no weights are used here.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

np = pytest.importorskip("numpy")

from medimg_kaggle.adapters import EchoNetDynamicAdapter, ThyroidTrfeAdapter, get_adapter  # noqa: E402
from medimg_kaggle.adapters.eco_common import (  # noqa: E402
    AcquisitionError,
    resize_bilinear,
    safe_torch_load,
)
from medimg_kaggle.adapters.echonet_dynamic import (  # noqa: E402
    NormalizationError,
    ef_category,
    iter_clip_batches,
    preprocess_video,
    resolve_normalization,
)
from medimg_kaggle.modules import get_module, registered_implementations, run_module  # noqa: E402
from medimg_kaggle.qa import tirads  # noqa: E402

ECO_MODULES = ("eco_technical_qa", "eco_thyroid_tirads", "eco_echo_ef")


# --------------------------------------------------------------------------- fakes


class _T:
    """Minimal tensor stand-in backed by a numpy array."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def float(self):
        return self

    def to(self, device):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


LICENSE_ENV_VARS = ("MEDIMG_ENABLE_MODELS", "MEDIMG_ALLOW_NON_COMMERCIAL", "MEDIMG_ALLOW_GATED",
                    "MEDIMG_ALLOW_RESTRICTED_WEIGHTS")


@pytest.fixture(autouse=True)
def _no_license_opt_in(monkeypatch):
    """Licencias solo informativas: todas las pruebas corren SIN ningún opt-in."""
    for var in LICENSE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def fake_torch(monkeypatch):
    mod = types.ModuleType("torch")
    mod.no_grad = lambda: _NoGrad()
    mod.from_numpy = _T
    mod.cuda = types.SimpleNamespace(is_available=lambda: False)
    mod.load_calls = []

    def _load(path, **kwargs):
        mod.load_calls.append(kwargs)
        return {"state_dict": {}}

    mod.load = _load
    monkeypatch.setitem(sys.modules, "torch", mod)
    return mod


class FakeEFModel:
    """Predicts EF from mean clip intensity so different inputs give different values."""

    def __init__(self, ef=55.0):
        self.ef = ef
        self.shapes = []

    def __call__(self, batch):
        self.shapes.append(batch.a.shape)
        return _T(np.full((batch.a.shape[0], 1), self.ef, dtype=np.float32))


class FakeTrfe:
    """Returns (nodule, gland, cls) logits with a fixed rectangle as the nodule."""

    def __init__(self, box):
        self.box = box  # y0, x0, y1, x1 on the 224x224 grid
        self.inputs = []

    def __call__(self, x):
        self.inputs.append(x.a.shape)
        logits = np.full((1, 1, 224, 224), -10.0, dtype=np.float32)
        y0, x0, y1, x1 = self.box
        logits[..., y0:y1, x0:x1] = 10.0
        return _T(logits), _T(np.zeros_like(logits)), _T(np.zeros((1, 1)))


SYNTH_STUDY_UID = "1.2.826.0.1.3680043.99999.1"
SYNTH_PATIENT_ID = "SYNTH-PT-0001"


def _us_dicom(path, pixels, **tags):
    pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.6.1"  # US Image Storage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "US"
    pixels = np.asarray(pixels, dtype=np.uint8)
    if pixels.ndim == 3:
        ds.NumberOfFrames = pixels.shape[0]
        rows, cols = pixels.shape[1:]
    else:
        rows, cols = pixels.shape
    ds.Rows, ds.Columns = rows, cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.tobytes()
    # Synthetic identity (never real data); pass None to omit a tag.
    tags = {"StudyInstanceUID": SYNTH_STUDY_UID, "PatientID": SYNTH_PATIENT_ID, **tags}
    for k, v in tags.items():
        if v is not None:
            setattr(ds, k, v)
    ds.save_as(path)
    return path


def _speckle(shape, seed=0, mean=90.0, sd=30.0):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(mean, sd, shape), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- registry


def test_eco_modules_registered_and_implemented():
    impls = registered_implementations()
    for mid in ECO_MODULES:
        assert get_module(mid)["status"] == "implemented"
        assert mid in impls


def test_eco_adapters_registered():
    assert isinstance(get_adapter("echonet_dynamic"), EchoNetDynamicAdapter)
    assert isinstance(get_adapter("thyroid_tirads_model"), ThyroidTrfeAdapter)


def test_catalog_records_eco_licenses_but_enables_models():
    from medimg_kaggle.catalog import get_model

    # Los flags siguen en el catálogo como registro, pero los modelos están habilitados.
    ef = get_model("echonet_dynamic")
    assert "non_commercial" in ef["license_flags"] and ef["default_enabled"] is True
    assert ef["license_source"].startswith("https://")
    thy = get_model("thyroid_tirads_model")
    assert thy["upstream_repo"].startswith("https://github.com/haifangong/")
    assert "custom" in thy["license_flags"] and thy["default_enabled"] is True


# --------------------------------------------------------------------------- helpers


def test_resize_bilinear_shapes_and_constant():
    img = np.full((50, 80, 3), 7.0, dtype=np.float32)
    out = resize_bilinear(img, 112, 112)
    assert out.shape == (112, 112, 3)
    assert np.allclose(out, 7.0)


# --------------------------------------------------------------------------- TI-RADS


def test_tirads_points_and_levels():
    tr5 = tirads.score(
        {"composition": "solid", "echogenicity": "very_hypoechoic", "shape": "taller_than_wide",
         "margin": "irregular", "echogenic_foci": ["punctate"]},
        max_diameter_cm=1.2,
    )
    assert tr5["points"] == 2 + 3 + 3 + 2 + 3
    assert tr5["tirads"] == "TR5" and tr5["complete"]
    assert tr5["recommendation"].startswith("FNA")

    tr3 = tirads.score({"composition": "solid", "echogenicity": "isoechoic", "shape": "wider_than_tall",
                        "margin": "smooth", "echogenic_foci": "none"}, max_diameter_cm=1.8)
    assert tr3["points"] == 3 and tr3["tirads"] == "TR3"
    assert tr3["recommendation"].startswith("follow-up")

    spongy = tirads.score({"composition": "spongiform", "echogenicity": "hypoechoic", "shape": "wider_than_tall",
                           "margin": "smooth", "echogenic_foci": "none"})
    assert spongy["tirads"] == "TR1" and spongy["points"] == 0

    cyst = tirads.score({"composition": "cystic", "echogenicity": "hypoechoic"})
    assert cyst["breakdown"]["echogenicity"]["points"] == 0
    assert cyst["complete"] is False and "margin" in cyst["not_assessed"]

    assert [tirads.level_for_points(p) for p in (0, 1, 2, 3, 4, 6, 7, 12)] == [1, 2, 2, 3, 4, 4, 5, 5]
    with pytest.raises(ValueError):
        tirads.score({"composition": "bogus"})


# --------------------------------------------------------------------------- technical QA


def test_eco_technical_qa_good_and_bad(tmp_path):
    pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    region = Dataset()
    region.PhysicalUnitsXDirection = 3
    region.PhysicalUnitsYDirection = 3
    region.PhysicalDeltaX = 0.01
    region.PhysicalDeltaY = 0.01
    _us_dicom(good_dir / "a.dcm", _speckle((64, 64)), BodyPartExamined="THYROID", BurnedInAnnotation="NO",
              TransducerData="L12-5", ProtocolName="TIROIDES", SequenceOfUltrasoundRegions=[region])
    r = run_module("eco_technical_qa", good_dir, order={"modality": "US", "body_part": "THYROID",
                                                        "preset_keywords": ["TIROIDES"]})
    assert r["issues"] == [], r["issues"]
    assert r["files"][0]["pixel_spacing_mm"] == [pytest.approx(0.1), pytest.approx(0.1)]

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    _us_dicom(bad_dir / "b.dcm", np.zeros((64, 64)), BurnedInAnnotation="YES", BodyPartExamined="HEART",
              Laterality="L")
    _us_dicom(bad_dir / "c.dcm", _speckle((64, 64), seed=1), Laterality="R")
    r = run_module("eco_technical_qa", bad_dir)
    text = " | ".join(r["issues"])
    assert r["n_files"] == 2
    assert "BurnedInAnnotation=YES" in text
    assert "no physical calibration" in text
    assert "mostly empty" in text
    assert "requires a cine loop" in text
    assert "inconsistent laterality" in text


def test_eco_technical_qa_cine_without_frame_time(tmp_path):
    f = _us_dicom(tmp_path / "cine.dcm", _speckle((4, 32, 32)), PixelSpacing=[0.2, 0.2])
    r = run_module("eco_technical_qa", f)
    assert any("no FrameTime" in i for i in r["issues"])
    assert r["files"][0]["number_of_frames"] == 4


def test_eco_technical_qa_burned_in_marks_case_and_blocks_export(tmp_path):
    study = tmp_path / "s"
    study.mkdir()
    _us_dicom(study / "a.dcm", _speckle((64, 64)), BurnedInAnnotation="YES", PixelSpacing=[0.1, 0.1])
    _us_dicom(study / "b.dcm", _speckle((64, 64), seed=2), BurnedInAnnotation="NO", PixelSpacing=[0.1, 0.1])
    r = run_module("eco_technical_qa", study)
    assert r["phi_risk"] is True and r["pixel_export_blocked"] is True
    from medimg_kaggle.adapters.eco_common import file_pseudo_id

    tag = file_pseudo_id(study / "a.dcm", study)
    assert any(i.startswith(f"{tag}: BurnedInAnnotation=YES") and "export blocked" in i for i in r["issues"])

    clean = tmp_path / "clean"
    clean.mkdir()
    _us_dicom(clean / "b.dcm", _speckle((64, 64)), BurnedInAnnotation="NO", PixelSpacing=[0.1, 0.1])
    assert run_module("eco_technical_qa", clean)["pixel_export_blocked"] is False


def test_eco_technical_qa_single_study_and_acquisition(tmp_path):
    study = tmp_path / "s"
    study.mkdir()
    _us_dicom(study / "a.dcm", _speckle((64, 64)), StudyInstanceUID="1.1", BodyPartExamined="HEART",
              PixelSpacing=[0.1, 0.1])
    _us_dicom(study / "b.dcm", _speckle((64, 64)), StudyInstanceUID="2.2", BodyPartExamined="HEART",
              PixelSpacing=[0.1, 0.1])
    r = run_module("eco_technical_qa", study, order={"acquisition": "thyroid", "require_cine": False})
    assert r["n_studies"] == 2
    assert any("mixes 2 studies" in i for i in r["issues"])
    assert any("expected thyroid acquisition" in i for i in r["issues"])

    ok = tmp_path / "ok"
    ok.mkdir()
    _us_dicom(ok / "a.dcm", _speckle((64, 64)), StudyInstanceUID="1.1", BodyPartExamined="THYROID",
              PixelSpacing=[0.1, 0.1], BurnedInAnnotation="NO")
    r = run_module("eco_technical_qa", ok, order={"acquisition": "thyroid"})
    assert r["issues"] == [] and r["n_studies"] == 1


def _run_runner(tmp_path, monkeypatch, module_id):
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("MEDIMG_MODULE_ID", module_id)
    monkeypatch.setenv("MEDIMG_DATASET", "ds")
    monkeypatch.setenv("MEDIMG_SKIP_PIP", "1")
    spec = importlib.util.spec_from_file_location(f"runner_eco_{module_id}", root / "kaggle" / "runner_template.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.KAGGLE_INPUT_ROOT = tmp_path / "input"
    r.KAGGLE_OUTPUT_ROOT = tmp_path / "out"
    code = r.main()
    return code, json.loads((tmp_path / "out" / "manifest.json").read_text())


def test_runner_marks_pixel_export_blocked(tmp_path, monkeypatch):
    case = tmp_path / "input" / "ds" / "case1"
    case.mkdir(parents=True)
    _us_dicom(case / "a.dcm", _speckle((64, 64)), BurnedInAnnotation="YES", PixelSpacing=[0.1, 0.1])
    code, manifest = _run_runner(tmp_path, monkeypatch, "eco_technical_qa")
    assert code == 0
    run = manifest["runs"][0]
    assert run["status"] == "ok" and run["pixel_export_blocked"] is True
    assert run["redacted_fields"] == 0 and run["metadata"]["files"][0]["file_pseudo_id"].startswith("file-")
    text = json.dumps(manifest)
    assert "case1" not in text and str(tmp_path) not in text and SYNTH_STUDY_UID not in text


def test_runner_manifest_for_failing_eco_input_has_no_paths_or_traceback(tmp_path, monkeypatch):
    # Mixed patients make eco_echo_ef raise; the error must not leak names, paths, UIDs or a traceback.
    case = tmp_path / "input" / "ds" / "SYNTH-PATIENT-42_estudio"
    case.mkdir(parents=True)
    _us_dicom(case / "IM_revelador_1.dcm", _speckle((8, 32, 32)), **A4C_TAGS)
    _us_dicom(case / "IM_revelador_2.dcm", _speckle((8, 32, 32)), PatientID="SYNTH-PT-0002", **A4C_TAGS)
    code, manifest = _run_runner(tmp_path, monkeypatch, "eco_echo_ef")
    assert code not in (0, 4) and "blocked_by_license" not in json.dumps(manifest)
    assert manifest["license_notices"].get("echonet_dynamic")  # aviso informativo
    runs = manifest["runs"]
    assert runs and all(r["status"] == "error" for r in runs)
    text = json.dumps(manifest)
    for leak in ("SYNTH-PATIENT-42", "IM_revelador", str(tmp_path), SYNTH_STUDY_UID, SYNTH_PATIENT_ID,
                 "SYNTH-PT-0002", "Traceback", "traceback"):
        assert leak not in text, leak
    assert all("traceback" not in r and r["input"] == r["output_dir"] for r in runs)


# --------------------------------------------------------------------------- EF

#: Synthetic stand-ins for the training-set statistics (NOT EchoNet's real values).
TRAIN_MEAN = [30.0, 31.0, 32.0]
TRAIN_STD = [45.0, 46.0, 47.0]
A4C_TAGS = dict(BodyPartExamined="HEART", SeriesDescription="TTE A4C", FrameTime=33.3, BurnedInAnnotation="NO")


def test_preprocess_uses_given_training_stats_not_video_stats():
    frames = _speckle((10, 40, 50, 3)).astype(np.float32)
    video = preprocess_video(frames, TRAIN_MEAN, TRAIN_STD)
    assert video.shape == (3, 10, 112, 112)
    resized = resize_bilinear(frames[0], 112, 112)
    for c in range(3):
        expected = (resized[..., c] - TRAIN_MEAN[c]) / TRAIN_STD[c]
        assert np.allclose(video[c, 0], expected, atol=1e-4)
    # Using training stats, the evaluated cine is NOT re-centred on itself.
    assert abs(float(video.mean())) > 0.5
    with pytest.raises(NormalizationError):
        preprocess_video(frames, None, None)


def test_resolve_normalization_sources(tmp_path, monkeypatch):
    monkeypatch.delenv("MEDIMG_ECHONET_MEAN", raising=False)
    monkeypatch.delenv("MEDIMG_ECHONET_STD", raising=False)
    with pytest.raises(NormalizationError, match="TRAINING-set"):
        resolve_normalization({}, None, {"state_dict": {}})
    assert resolve_normalization({"mean": 30, "std": 40})[2] == "options"
    weights = tmp_path / "ef.pt"
    (tmp_path / "ef.pt.norm.json").write_text(json.dumps({"mean": TRAIN_MEAN, "std": TRAIN_STD}))
    mean, std, src = resolve_normalization({}, str(weights))
    assert mean == TRAIN_MEAN and std == TRAIN_STD and src.endswith(".norm.json")
    assert resolve_normalization({}, None, {"mean": np.array(TRAIN_MEAN), "std": np.array(TRAIN_STD)})[2] == "checkpoint"
    monkeypatch.setenv("MEDIMG_ECHONET_MEAN", "30,31,32")
    monkeypatch.setenv("MEDIMG_ECHONET_STD", "45;46;47")
    assert resolve_normalization({}, str(weights)) == (TRAIN_MEAN, TRAIN_STD, "env")
    with pytest.raises(NormalizationError):
        resolve_normalization({"mean": [1, 2], "std": [1, 1, 1]})
    with pytest.raises(NormalizationError):
        resolve_normalization({"mean": 1, "std": 0})


def test_iter_clip_batches_is_lazy_and_bounded():
    video = preprocess_video(_speckle((10, 40, 50, 3)), TRAIN_MEAN, TRAIN_STD)
    gen = iter_clip_batches(video, frames=4, period=2, clip_stride=1, batch_size=3)
    assert isinstance(gen, types.GeneratorType)
    batches = list(gen)
    assert [b[1].shape[0] for b in batches] == [3, 1]
    assert all(b[1].shape[1:] == (3, 4, 112, 112) for b in batches)
    assert [int(s) for b in batches for s in b[0]] == [0, 1, 2, 3]
    # 10 < 32*2 -> zero padded to 64 frames, like upstream: starts = arange(64 - 31*2)
    short = list(iter_clip_batches(video, frames=32, period=2, batch_size=16))
    assert len(short) == 1 and list(short[0][0]) == [0, 1]
    assert np.all(short[0][1][:, :, -1] == 0)
    capped = list(iter_clip_batches(video, frames=2, period=1, max_clips=3, batch_size=2))
    assert sum(len(b[0]) for b in capped) == 3
    assert ef_category(35).startswith("reduced") and ef_category(45).startswith("mildly")


def test_safe_torch_load_uses_weights_only(tmp_path, fake_torch):
    safe_torch_load(tmp_path / "w.pt", "cpu")
    assert fake_torch.load_calls == [{"map_location": "cpu", "weights_only": True}]


def test_echonet_checkpoint_loaded_with_weights_only(tmp_path, fake_torch, monkeypatch):
    from medimg_kaggle.adapters import echonet_dynamic as mod

    monkeypatch.setattr(mod, "build_model", lambda state, device: FakeEFModel(50.0))
    f = _us_dicom(tmp_path / "a4c.dcm", _speckle((12, 48, 48)), **A4C_TAGS)
    out = EchoNetDynamicAdapter().run(f, tmp_path / "out", weights=str(tmp_path / "w.pt"),
                                      mean=TRAIN_MEAN, std=TRAIN_STD, frames=4)
    assert fake_torch.load_calls and all(c["weights_only"] is True for c in fake_torch.load_calls)
    assert out.metadata["ef_percent"] == pytest.approx(50.0)


def test_echo_ef_requires_local_weights_not_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("MEDIMG_ECHONET_WEIGHTS", raising=False)
    f = tmp_path / "cine.npy"
    np.save(f, _speckle((8, 32, 32)))
    with pytest.raises(RuntimeError, match="local checkpoint"):
        EchoNetDynamicAdapter().run(f, tmp_path / "out")


def test_echo_ef_refuses_without_training_stats(tmp_path, fake_torch, monkeypatch):
    monkeypatch.delenv("MEDIMG_ECHONET_MEAN", raising=False)
    monkeypatch.delenv("MEDIMG_ECHONET_STD", raising=False)
    f = _us_dicom(tmp_path / "a4c.dcm", _speckle((12, 48, 48)), **A4C_TAGS)
    with pytest.raises(NormalizationError):
        EchoNetDynamicAdapter().run(f, tmp_path / "out", model=FakeEFModel())


def test_echo_ef_module_with_mocked_model(tmp_path, fake_torch):
    f = _us_dicom(tmp_path / "a4c.dcm", _speckle((12, 48, 48)), **A4C_TAGS)
    model = FakeEFModel(ef=35.0)
    out = run_module("eco_echo_ef", f, output_dir=tmp_path / "out", model=model, frames=4, period=2,
                     batch_size=3, mean=TRAIN_MEAN, std=TRAIN_STD, order={"reported_ef": 60})
    assert out["ef_percent"] == pytest.approx(35.0)
    assert out["ef_category"].startswith("reduced")
    assert out["n_clips"] == 12 - 3 * 2
    assert max(s[0] for s in model.shapes) <= 3  # never more than one batch in memory
    assert all(s[1:] == (3, 4, 112, 112) for s in model.shapes)
    assert out["normalization"] == {"mean": TRAIN_MEAN, "std": TRAIN_STD, "source": "options"}
    assert out["frame_time_ms"] == pytest.approx(33.3)
    assert out["pixel_export_blocked"] is False
    assert any("EF discrepancy" in i for i in out["issues"])
    assert any("category differs" in i for i in out["issues"])
    saved = json.loads((tmp_path / "out" / "ef.json").read_text())
    assert saved["ef_percent"] == pytest.approx(35.0)

    agree = run_module("eco_echo_ef", f, output_dir=tmp_path / "out2", model=FakeEFModel(58.0), frames=4,
                       mean=TRAIN_MEAN, std=TRAIN_STD, reported_ef=60)
    assert agree["issues"] == []


def test_echo_ef_rejects_wrong_acquisition(tmp_path, fake_torch):
    kw = dict(model=FakeEFModel(), mean=TRAIN_MEAN, std=TRAIN_STD, frames=4)
    still = _us_dicom(tmp_path / "still.dcm", _speckle((32, 32)), BodyPartExamined="HEART", SeriesDescription="A4C")
    with pytest.raises(AcquisitionError, match="cine"):
        EchoNetDynamicAdapter().run(still, tmp_path / "o1", **kw)
    thyroid_cine = _us_dicom(tmp_path / "thy.dcm", _speckle((8, 32, 32)), BodyPartExamined="THYROID")
    with pytest.raises(AcquisitionError, match="apical 4-chamber"):
        EchoNetDynamicAdapter().run(thyroid_cine, tmp_path / "o2", **kw)
    plax = _us_dicom(tmp_path / "plax.dcm", _speckle((8, 32, 32)), BodyPartExamined="HEART", SeriesDescription="PLAX")
    with pytest.raises(AcquisitionError, match="apical 4-chamber"):
        EchoNetDynamicAdapter().run(plax, tmp_path / "o3", **kw)
    # Explicit override runs but is recorded in the output.
    out = EchoNetDynamicAdapter().run(plax, tmp_path / "o4", skip_acquisition_check=True, **kw)
    assert any("SKIPPED" in f for f in out.metadata["flags"])


def test_echo_ef_view_from_view_code_sequence(tmp_path, fake_torch):
    pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset

    from medimg_kaggle.adapters.eco_common import file_pseudo_id

    view = Dataset()
    view.CodeMeaning = "Apical four chamber"
    f = _us_dicom(tmp_path / "a4c.dcm", _speckle((8, 32, 32)), BodyPartExamined="HEART", ViewCodeSequence=[view])
    out = EchoNetDynamicAdapter().run(f, tmp_path / "o", model=FakeEFModel(), mean=TRAIN_MEAN, std=TRAIN_STD, frames=4)
    assert "source_file" not in out.metadata
    assert out.metadata["source_pseudo_id"] == file_pseudo_id(f)


def test_echo_ef_npy_requires_asserted_acquisition(tmp_path, fake_torch):
    f = tmp_path / "cine.npy"
    np.save(f, _speckle((8, 32, 32)))
    kw = dict(model=FakeEFModel(), mean=TRAIN_MEAN, std=TRAIN_STD, frames=4)
    with pytest.raises(AcquisitionError, match="no DICOM headers"):
        EchoNetDynamicAdapter().run(f, tmp_path / "o1", **kw)
    out = EchoNetDynamicAdapter().run(f, tmp_path / "o2", acquisition="a4c", **kw)
    assert any("asserted by caller" in x for x in out.metadata["flags"])


def test_echo_ef_folder_must_be_single_study_and_picks_matching_file(tmp_path, fake_torch):
    kw = dict(model=FakeEFModel(), mean=TRAIN_MEAN, std=TRAIN_STD, frames=4)
    study = tmp_path / "study"
    study.mkdir()
    _us_dicom(study / "1_plax.dcm", _speckle((8, 32, 32)), StudyInstanceUID="1.2.3", BodyPartExamined="HEART",
              SeriesDescription="PLAX")
    _us_dicom(study / "2_a4c.dcm", _speckle((8, 32, 32)), StudyInstanceUID="1.2.3", **A4C_TAGS)
    out = EchoNetDynamicAdapter().run(study, tmp_path / "o1", **kw)
    from medimg_kaggle.adapters.eco_common import file_pseudo_id

    assert out.metadata["source_pseudo_id"] == file_pseudo_id(study / "2_a4c.dcm", study)

    _us_dicom(study / "3_other.dcm", _speckle((8, 32, 32)), StudyInstanceUID="9.9.9", **A4C_TAGS)
    with pytest.raises(AcquisitionError, match="mixes 2 studies"):
        EchoNetDynamicAdapter().run(study, tmp_path / "o2", **kw)


def test_echo_ef_burned_in_marks_case(tmp_path, fake_torch):
    tags = {**A4C_TAGS, "BurnedInAnnotation": "YES"}
    f = _us_dicom(tmp_path / "a4c.dcm", _speckle((8, 32, 32)), **tags)
    out = run_module("eco_echo_ef", f, output_dir=tmp_path / "o", model=FakeEFModel(), mean=TRAIN_MEAN,
                     std=TRAIN_STD, frames=4)
    assert out["phi_risk"] and out["pixel_export_blocked"]
    assert any("BurnedInAnnotation=YES" in i for i in out["issues"])
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == ["ef.json"]


# --------------------------------------------------------------------------- thyroid

THYROID_TAGS = dict(BodyPartExamined="THYROID", PixelSpacing=[0.2, 0.2], BurnedInAnnotation="NO")


def test_eco_models_run_without_opt_in_and_record_license_notices(tmp_path, fake_torch):
    # Licencias solo informativas: sin env vars ni opciones, los dos módulos corren.
    thy = _us_dicom(tmp_path / "thy.dcm", _speckle((200, 200)), **THYROID_TAGS)
    a4c = _us_dicom(tmp_path / "a4c.dcm", _speckle((8, 32, 32)), **A4C_TAGS)
    cases = {
        "eco_thyroid_tirads": (thy, dict(model=FakeTrfe(box=(60, 60, 120, 120)))),
        "eco_echo_ef": (a4c, dict(model=FakeEFModel(), mean=TRAIN_MEAN, std=TRAIN_STD, frames=4)),
    }
    for module, (f, kw) in cases.items():
        base = run_module(module, f, output_dir=tmp_path / f"{module}_a", **kw)
        assert base["license_note"] and isinstance(base["license_notices"], list)
        # Las opciones antiguas se aceptan y no cambian nada.
        old = run_module(module, f, output_dir=tmp_path / f"{module}_b", allow_non_commercial=False,
                         allow_gated=False, enable_models=[], allow_restricted_weights=False, **kw)
        strip = lambda r: {k: v for k, v in r.items() if k not in ("output_path", "mask_path")}  # noqa: E731
        assert strip(old) == strip(base)
        assert not any("licen" in i.lower() for i in base["issues"])
    ef = run_module("eco_echo_ef", a4c, output_dir=tmp_path / "ef", **cases["eco_echo_ef"][1])
    assert ef["license_notices"]  # non_commercial queda registrado como aviso


def test_thyroid_requires_local_weights_not_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("MEDIMG_TRFE_WEIGHTS", raising=False)
    monkeypatch.delenv("MEDIMG_TRFE_REPO", raising=False)
    f = _us_dicom(tmp_path / "thy.dcm", _speckle((64, 64)), **THYROID_TAGS)
    with pytest.raises(RuntimeError, match="nothing is downloaded"):
        run_module("eco_thyroid_tirads", f, output_dir=tmp_path / "out")


def test_trfe_weights_loaded_with_weights_only(tmp_path, fake_torch, monkeypatch):
    from medimg_kaggle.adapters import thyroid_trfe as mod

    repo = tmp_path / "trfe"
    (repo / "model").mkdir(parents=True)
    (repo / "model" / "__init__.py").write_text("")
    (repo / "model" / "trfeplus.py").write_text(
        "class TRFEPLUS:\n"
        "    def __init__(self, in_ch, out_ch): self.loaded = None\n"
        "    def load_state_dict(self, s): self.loaded = s\n"
        "    def to(self, d): return self\n"
        "    def eval(self): return self\n"
    )
    monkeypatch.delitem(sys.modules, "model", raising=False)
    monkeypatch.delitem(sys.modules, "model.trfeplus", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    net = mod.load_trfeplus(repo, tmp_path / "trfe-plus_best.pth")
    assert fake_torch.load_calls == [{"map_location": "cpu", "weights_only": True}]
    assert net.loaded == {}


def test_thyroid_tirads_with_mocked_trfe(tmp_path, fake_torch):
    pixels = _speckle((200, 200), mean=120)
    pixels[60:140, 80:120] = 40  # hypoechoic, taller-than-wide synthetic "nodule"
    f = _us_dicom(tmp_path / "thy.dcm", pixels, **THYROID_TAGS)
    # 224/200 scale: rows 60..140 -> ~67..157, cols 80..120 -> ~90..134
    model = FakeTrfe(box=(67, 90, 157, 134))
    out = run_module(
        "eco_thyroid_tirads", f, output_dir=tmp_path / "out", model=model,
        order={"reported_tirads": "TR3",
               "tirads_features": {"composition": "solid", "echogenicity": "hypoechoic",
                                   "margin": "smooth", "echogenic_foci": "none"}},
    )
    assert model.inputs == [(1, 3, 224, 224)]
    nod = out["nodule"]
    assert nod["nodule_found"] and nod["taller_than_wide"]
    assert nod["height_mm"] == pytest.approx(16.0, abs=0.6)
    assert nod["width_mm"] == pytest.approx(8.0, abs=0.6)
    assert nod["echogenicity_ratio_hint"] < 0.6
    t = out["tirads"]
    assert t["breakdown"]["shape"]["value"] == "taller_than_wide"
    assert t["points"] == 2 + 2 + 3 and t["tirads"] == "TR5" and t["complete"]
    assert t["recommendation"].startswith("FNA")
    assert any("TI-RADS discrepancy: report TR3, computed TR5" in i for i in out["issues"])
    assert out["pixel_export_blocked"] is False
    assert np.load(out["mask_path"]).shape == (200, 200)


def test_thyroid_rejects_wrong_acquisition_and_mixed_studies(tmp_path, fake_torch):
    model = FakeTrfe(box=(60, 60, 120, 120))
    heart = _us_dicom(tmp_path / "heart.dcm", _speckle((64, 64)), BodyPartExamined="HEART")
    with pytest.raises(AcquisitionError, match="thyroid"):
        run_module("eco_thyroid_tirads", heart, output_dir=tmp_path / "o1", model=model)
    ct = _us_dicom(tmp_path / "ct.dcm", _speckle((64, 64)), Modality="CT", BodyPartExamined="THYROID")
    with pytest.raises(AcquisitionError, match="not 'US'"):
        run_module("eco_thyroid_tirads", ct, output_dir=tmp_path / "o2", model=model)
    desc = _us_dicom(tmp_path / "desc.dcm", _speckle((64, 64)), StudyDescription="ECO TIROIDES")
    assert run_module("eco_thyroid_tirads", desc, output_dir=tmp_path / "o3", model=model)["nodule"]["nodule_found"]

    mixed = tmp_path / "mixed"
    mixed.mkdir()
    _us_dicom(mixed / "a.dcm", _speckle((64, 64)), StudyInstanceUID="1.1", **THYROID_TAGS)
    _us_dicom(mixed / "b.dcm", _speckle((64, 64)), StudyInstanceUID="2.2", **THYROID_TAGS)
    with pytest.raises(AcquisitionError, match="mixes 2 studies"):
        run_module("eco_thyroid_tirads", mixed, output_dir=tmp_path / "o4", model=model)


def test_thyroid_burned_in_blocks_mask_export(tmp_path, fake_torch):
    tags = {**THYROID_TAGS, "BurnedInAnnotation": "YES"}
    f = _us_dicom(tmp_path / "thy.dcm", _speckle((64, 64)), **tags)
    out = run_module("eco_thyroid_tirads", f, output_dir=tmp_path / "o", model=FakeTrfe(box=(60, 60, 120, 120)))
    assert out["phi_risk"] and out["pixel_export_blocked"]
    assert out["mask_path"] is None
    assert any("export blocked" in i for i in out["issues"])
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == ["thyroid_tirads.json"]


def test_thyroid_partial_features_lower_bound_and_no_nodule(tmp_path, fake_torch):
    np.save(tmp_path / "img.npy", _speckle((100, 100)))
    with pytest.raises(AcquisitionError):
        run_module("eco_thyroid_tirads", tmp_path / "img.npy", output_dir=tmp_path / "o0",
                   model=FakeTrfe(box=(100, 50, 120, 170)))
    out = run_module("eco_thyroid_tirads", tmp_path / "img.npy", output_dir=tmp_path / "o1",
                     model=FakeTrfe(box=(100, 50, 120, 170)), reported_tirads=1, acquisition="thyroid")
    t = out["tirads"]
    assert not t["complete"] and t["tirads"] == "TR1"  # wider-than-tall only: 0 points
    assert t["max_diameter_cm"] is None
    assert any("lower bound" in i for i in out["issues"])
    assert any("pixel spacing" in i for i in out["issues"])
    assert any("asserted by caller" in i for i in out["issues"])

    empty = run_module("eco_thyroid_tirads", tmp_path / "img.npy", output_dir=tmp_path / "o2",
                       model=FakeTrfe(box=(0, 0, 0, 0)), acquisition="thyroid")
    assert empty["tirads"] is None and any("no nodule" in i for i in empty["issues"])


# --------------------------------------------------------------------------- pseudonymization / identity


def _assert_no_clear_identifiers(payload, *secrets):
    text = json.dumps(payload, default=str)
    assert "source_file" not in text and '"file":' not in text
    for value in secrets:
        assert str(value) not in text, value


def test_pseudonymize_matches_common_contract_formula(monkeypatch):
    import hashlib
    import hmac

    from medimg_kaggle.adapters.eco_common import pseudonymize

    monkeypatch.setenv("MEDIMG_PSEUDO_KEY", "clave-sintetica")
    expected = hmac.new(b"clave-sintetica", f"st:{SYNTH_STUDY_UID}".encode(), hashlib.sha256).hexdigest()[:16]
    assert pseudonymize(f" {SYNTH_STUDY_UID} ", "st") == f"st-{expected}"
    assert pseudonymize("", "st") is None and pseudonymize(None, "file") is None
    monkeypatch.delenv("MEDIMG_PSEUDO_KEY")
    eph = pseudonymize(SYNTH_STUDY_UID, "st")  # ephemeral per-process key: stable within the run
    assert eph == pseudonymize(SYNTH_STUDY_UID, "st") and eph != f"st-{expected}"


def test_eco_technical_qa_output_has_no_paths_or_uids(tmp_path):
    study = tmp_path / "estudio_sintetico"
    study.mkdir()
    _us_dicom(study / "nombre_revelador.dcm", _speckle((64, 64)), PixelSpacing=[0.1, 0.1], BurnedInAnnotation="NO")
    r = run_module("eco_technical_qa", study)
    _assert_no_clear_identifiers(r, SYNTH_STUDY_UID, SYNTH_PATIENT_ID, "nombre_revelador", str(tmp_path))
    f = r["files"][0]
    assert f["file_pseudo_id"].startswith("file-") and f["study_pseudo_id"].startswith("st-")
    assert f["patient_pseudo_id"].startswith("pt-")
    assert r["identity"]["status"] == "consistent" and r["identity"]["study_pseudo_id"] == f["study_pseudo_id"]


def test_eco_technical_qa_flags_mixed_patients_and_missing_ids(tmp_path):
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    _us_dicom(mixed / "a.dcm", _speckle((64, 64)), PixelSpacing=[0.1, 0.1], BurnedInAnnotation="NO")
    _us_dicom(mixed / "b.dcm", _speckle((64, 64)), PixelSpacing=[0.1, 0.1], BurnedInAnnotation="NO",
              PatientID="SYNTH-PT-0002")
    r = run_module("eco_technical_qa", mixed)
    assert r["n_studies"] == 1 and r["n_patients"] == 2
    assert any("mixes 2 patients (PatientID)" in i for i in r["issues"])
    assert r["identity"]["status"] == "mixed"
    _assert_no_clear_identifiers(r, SYNTH_PATIENT_ID, "SYNTH-PT-0002")

    for tag in ("StudyInstanceUID", "PatientID"):
        missing = tmp_path / f"missing_{tag}"
        missing.mkdir()
        _us_dicom(missing / "a.dcm", _speckle((64, 64)), PixelSpacing=[0.1, 0.1], BurnedInAnnotation="NO")
        _us_dicom(missing / "b.dcm", _speckle((64, 64)), PixelSpacing=[0.1, 0.1], BurnedInAnnotation="NO",
                  **{tag: ""})
        r = run_module("eco_technical_qa", missing)
        assert r["identity"]["status"] == "missing"
        assert any("identity not verified" in i and f"{tag} empty in 1/2" in i for i in r["issues"])


def test_echo_ef_output_has_no_paths_or_uids(tmp_path, fake_torch):
    study = tmp_path / "estudio_sintetico"
    study.mkdir()
    _us_dicom(study / "nombre_revelador.dcm", _speckle((8, 32, 32)), **A4C_TAGS)
    out = run_module("eco_echo_ef", study, output_dir=tmp_path / "o", model=FakeEFModel(), mean=TRAIN_MEAN,
                     std=TRAIN_STD, frames=4)
    meta = {k: v for k, v in out.items() if k != "output_path"}  # output_path is the job's own output dir
    _assert_no_clear_identifiers(meta, SYNTH_STUDY_UID, SYNTH_PATIENT_ID, "nombre_revelador", str(study))
    saved = json.loads((tmp_path / "o" / "ef.json").read_text())
    _assert_no_clear_identifiers(saved, SYNTH_STUDY_UID, SYNTH_PATIENT_ID, "nombre_revelador", str(study))
    assert out["source_pseudo_id"].startswith("file-")
    assert out["identity"]["status"] == "consistent"
    assert out["identity"]["study_pseudo_id"].startswith("st-")
    assert out["identity"]["patient_pseudo_id"].startswith("pt-")
    assert not any("identity" in i for i in out["issues"])


def test_echo_ef_rejects_mixed_patients_and_marks_missing_ids(tmp_path, fake_torch):
    kw = dict(model=FakeEFModel(), mean=TRAIN_MEAN, std=TRAIN_STD, frames=4)
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    _us_dicom(mixed / "1.dcm", _speckle((8, 32, 32)), **A4C_TAGS)
    _us_dicom(mixed / "2.dcm", _speckle((8, 32, 32)), PatientID="SYNTH-PT-0002", **A4C_TAGS)
    with pytest.raises(AcquisitionError, match="mixes 2 patients") as err:
        EchoNetDynamicAdapter().run(mixed, tmp_path / "o1", **kw)
    assert SYNTH_PATIENT_ID not in str(err.value) and "SYNTH-PT-0002" not in str(err.value)

    for tag in ("StudyInstanceUID", "PatientID"):
        d = tmp_path / f"missing_{tag}"
        d.mkdir()
        _us_dicom(d / "a4c.dcm", _speckle((8, 32, 32)), **{tag: None}, **A4C_TAGS)
        out = EchoNetDynamicAdapter().run(d, tmp_path / f"o_{tag}", **kw).metadata
        assert out["identity"]["status"] == "missing"
        assert any("identity not verified" in x and tag in x for x in out["flags"])


def test_echo_ef_mixed_studies_error_has_no_paths(tmp_path, fake_torch):
    study = tmp_path / "nombre_revelador"
    study.mkdir()
    _us_dicom(study / "a.dcm", _speckle((8, 32, 32)), **A4C_TAGS)
    _us_dicom(study / "b.dcm", _speckle((8, 32, 32)), StudyInstanceUID="1.2.826.0.1.3680043.99999.2", **A4C_TAGS)
    with pytest.raises(AcquisitionError) as err:
        EchoNetDynamicAdapter().run(study, tmp_path / "o", model=FakeEFModel(), mean=TRAIN_MEAN, std=TRAIN_STD,
                                    frames=4)
    assert "nombre_revelador" not in str(err.value) and SYNTH_STUDY_UID not in str(err.value)
    plax = tmp_path / "plax_dir"
    plax.mkdir()
    _us_dicom(plax / "nombre_revelador.dcm", _speckle((8, 32, 32)), BodyPartExamined="HEART",
              SeriesDescription="PLAX")
    with pytest.raises(AcquisitionError, match="file-") as err:
        EchoNetDynamicAdapter().run(plax, tmp_path / "o2", model=FakeEFModel(), mean=TRAIN_MEAN, std=TRAIN_STD,
                                    frames=4)
    assert "nombre_revelador" not in str(err.value)


def test_echo_ef_npy_identity_unverified(tmp_path, fake_torch):
    f = tmp_path / "nombre_revelador.npy"
    np.save(f, _speckle((8, 32, 32)))
    out = EchoNetDynamicAdapter().run(f, tmp_path / "o", acquisition="a4c", model=FakeEFModel(), mean=TRAIN_MEAN,
                                      std=TRAIN_STD, frames=4).metadata
    assert out["identity"]["status"] == "unverified"
    assert any("identity not verified" in x for x in out["flags"])
    _assert_no_clear_identifiers(out, "nombre_revelador")


def test_thyroid_output_has_no_paths_and_checks_identity(tmp_path, fake_torch):
    model = FakeTrfe(box=(60, 60, 120, 120))
    study = tmp_path / "estudio_sintetico"
    study.mkdir()
    _us_dicom(study / "nombre_revelador.dcm", _speckle((100, 100)), **THYROID_TAGS)
    out = run_module("eco_thyroid_tirads", study, output_dir=tmp_path / "o", model=model)
    meta = {k: v for k, v in out.items() if k not in ("output_path", "mask_path")}
    _assert_no_clear_identifiers(meta, SYNTH_STUDY_UID, SYNTH_PATIENT_ID, "nombre_revelador", str(study))
    assert out["source_pseudo_id"].startswith("file-") and out["identity"]["status"] == "consistent"

    _us_dicom(study / "otro.dcm", _speckle((100, 100)), PatientID="SYNTH-PT-0002", **THYROID_TAGS)
    with pytest.raises(AcquisitionError, match="mixes 2 patients"):
        run_module("eco_thyroid_tirads", study, output_dir=tmp_path / "o2", model=model)

    missing = tmp_path / "missing"
    missing.mkdir()
    _us_dicom(missing / "a.dcm", _speckle((100, 100)), PatientID="", **THYROID_TAGS)
    out = run_module("eco_thyroid_tirads", missing, output_dir=tmp_path / "o3", model=model)
    assert out["identity"]["status"] == "missing"
    assert any("identity not verified" in i and "PatientID" in i for i in out["issues"])


def test_weights_field_is_content_hash_without_path(tmp_path, fake_torch, monkeypatch):
    import hashlib

    from medimg_kaggle.adapters import echonet_dynamic as mod
    from medimg_kaggle.adapters.eco_common import weights_fingerprint

    monkeypatch.setattr(mod, "build_model", lambda state, device: FakeEFModel(50.0))
    wdir = tmp_path / "pesos_privados"
    wdir.mkdir()
    w = wdir / "nombre_pesos_revelador.pt"
    content = b"pesos-sinteticos" * 100_000  # > 1 MiB: varios bloques
    w.write_bytes(content)
    (wdir / "nombre_pesos_revelador.pt.norm.json").write_text(json.dumps({"mean": TRAIN_MEAN, "std": TRAIN_STD}))
    f = _us_dicom(tmp_path / "a4c.dcm", _speckle((12, 48, 48)), **A4C_TAGS)
    out = EchoNetDynamicAdapter().run(f, tmp_path / "out", weights=str(w),
                                      frames=4).metadata
    expected = f"echonet_dynamic:sha256-{hashlib.sha256(content).hexdigest()[:16]}"
    assert out["weights"] == expected
    text = json.dumps(out)
    assert "nombre_pesos_revelador" not in text and "pesos_privados" not in text and str(tmp_path) not in text
    saved = (tmp_path / "out" / "ef.json").read_text()
    assert "nombre_pesos_revelador" not in saved and expected in saved

    assert weights_fingerprint("thyroid_tirads_model", None) == "thyroid_tirads_model:injected-model"
    assert weights_fingerprint("x", tmp_path / "no_existe.pt") == "x:sha256-unavailable"


# --------------------------------------------------------------------------- export allowlist


def _export(value, module_id=None, model_id=None, output_dir=None, replacements=None):
    from medimg_kaggle.qa import export

    return export.export_structured(value, export.schema_for(module_id=module_id, model_id=model_id),
                                    output_dir=output_dir, replacements=replacements)


def test_eco_schemas_declared():
    from medimg_kaggle.qa import export

    for module in ECO_MODULES:
        assert module in export.MODULE_SCHEMAS
    for model in ("thyroid_tirads_model", "echonet_dynamic"):
        assert model in export.ADAPTER_SCHEMAS


def test_eco_technical_qa_passes_allowlist_and_redacts_injected(tmp_path):
    study = tmp_path / "s"
    study.mkdir()
    view = {"TransducerData": "L12-5", "SeriesDescription": "ECO TIROIDES", "BodyPartExamined": "THYROID"}
    _us_dicom(study / "a.dcm", _speckle((64, 64)), PixelSpacing=[0.1, 0.1], BurnedInAnnotation="NO", **view)
    _us_dicom(study / "b.dcm", _speckle((8, 64, 64)), PixelSpacing=[0.1, 0.1], FrameTime=33.3, **view)
    r = run_module("eco_technical_qa", study, order={"acquisition": "thyroid"})
    clean, redacted = _export(r, module_id="eco_technical_qa")
    assert redacted == 0, clean
    assert clean == json.loads(json.dumps(r))

    r["files"][0]["file_pseudo_id"] = str(study / "a.dcm")
    r["files"][0]["study_pseudo_id"] = SYNTH_STUDY_UID
    r["identity"]["patient_pseudo_id"] = SYNTH_PATIENT_ID
    r["source_file"] = str(study / "a.dcm")
    r["issues"].append(f"fallo en {study / 'a.dcm'} con UID {SYNTH_STUDY_UID}")
    clean, redacted = _export(r, module_id="eco_technical_qa")
    assert redacted == 4  # 3 invalid pseudonyms + 1 unknown key
    text = json.dumps(clean)
    assert str(study) not in text and SYNTH_STUDY_UID not in text and SYNTH_PATIENT_ID not in text


def test_eco_echo_ef_passes_allowlist_and_redacts_injected(tmp_path, fake_torch):
    w = tmp_path / "w.pt"
    w.write_bytes(b"pesos-sinteticos")
    f = _us_dicom(tmp_path / "a4c.dcm", _speckle((8, 32, 32)), **A4C_TAGS)
    out_dir = tmp_path / "o"
    r = run_module("eco_echo_ef", f, output_dir=out_dir, model=FakeEFModel(), mean=TRAIN_MEAN, std=TRAIN_STD,
                   frames=4, reported_ef=60, weights=str(w))
    clean, redacted = _export(r, module_id="eco_echo_ef", output_dir=out_dir)
    assert redacted == 0, clean
    assert clean["output_path"] == "ef.json" and clean["weights"].startswith("echonet_dynamic:sha256-")
    meta = json.loads((out_dir / "ef.json").read_text())
    assert _export(meta, model_id="echonet_dynamic", output_dir=out_dir)[1] == 0

    r.update(weights=str(w), source_pseudo_id=str(f), output_path=str(tmp_path / "fuera.json"))
    r["identity"]["study_pseudo_id"] = SYNTH_STUDY_UID
    clean, redacted = _export(r, module_id="eco_echo_ef", output_dir=out_dir)
    assert redacted == 4
    text = json.dumps(clean)
    assert str(tmp_path) not in text and SYNTH_STUDY_UID not in text


def test_eco_thyroid_passes_allowlist_and_redacts_injected(tmp_path, fake_torch):
    f = _us_dicom(tmp_path / "thy.dcm", _speckle((200, 200)), **THYROID_TAGS)
    out_dir = tmp_path / "o"
    feats = {"composition": "solid", "echogenicity": "hypoechoic", "margin": "smooth",
             "echogenic_foci": ["punctate"]}
    r = run_module("eco_thyroid_tirads", f, output_dir=out_dir, model=FakeTrfe(box=(60, 60, 120, 120)),
                   features=feats, reported_tirads="TR3")
    clean, redacted = _export(r, module_id="eco_thyroid_tirads", output_dir=out_dir)
    assert redacted == 0, clean
    assert clean["mask_path"] == "nodule_mask.npy" and clean["output_path"] == "thyroid_tirads.json"
    assert clean["tirads"]["breakdown"]["echogenic_foci"]["value"] == ["punctate"]
    meta = json.loads((out_dir / "thyroid_tirads.json").read_text())
    assert _export(meta, model_id="thyroid_tirads_model", output_dir=out_dir)[1] == 0

    r["identity"]["patient_pseudo_id"] = SYNTH_PATIENT_ID
    r["mask_path"] = str(tmp_path / "thy.dcm")
    r["flags"].append(f"ruta {f}")
    clean, redacted = _export(r, module_id="eco_thyroid_tirads", output_dir=out_dir)
    assert redacted == 2
    text = json.dumps(clean)
    assert str(tmp_path) not in text and SYNTH_PATIENT_ID not in text


# --------------------------------------------------------------------------- carga robusta de pesos
import contextlib  # noqa: E402
from pathlib import Path  # noqa: E402
import zipfile  # noqa: E402

from medimg_kaggle.adapters import echonet_dynamic, thyroid_trfe  # noqa: E402
from medimg_kaggle.adapters.eco_common import repair_torch_archive  # noqa: E402


class _ZipTorch:
    """torch falso que lee el zip como PyTorchStreamReader: raíz = carpeta del primer registro."""

    def __init__(self):
        self.loaded: list[str] = []
        self.jit_loaded: list[str] = []
        self.jit = types.SimpleNamespace(load=self._jit_load)

    def load(self, path, map_location=None, weights_only=None):
        assert weights_only is True
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            root = names[0].split("/", 1)[0]
            if f"{root}/version" not in names and f"{root}/.data/version" not in names:
                raise RuntimeError('PytorchStreamReader failed reading zip archive: Expected hasRecord("version") to be true')
            if f"{root}/constants.pkl" in names:
                raise RuntimeError("this is a TorchScript archive; use torch.jit.load")
            self.loaded.append(Path(path).name)
            return {"state_dict": json.loads(zf.read(f"{root}/data.pkl"))}

    def _jit_load(self, path, map_location=None):
        self.jit_loaded.append(Path(path).name)
        return types.SimpleNamespace(state_dict=lambda: {"conv.weight": "jit"})


def _torch_zip(path: Path, entries: dict[str, bytes | str]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return path


@pytest.fixture
def zip_torch(monkeypatch):
    fake = _ZipTorch()
    mod = types.ModuleType("torch")
    mod.load, mod.jit = fake.load, fake.jit
    monkeypatch.setitem(sys.modules, "torch", mod)
    return fake


STATE = json.dumps({"conv.weight": [1, 2]})


def test_trfe_checkpoint_without_version_record_is_repaired(tmp_path, zip_torch):
    # Reproduce el fallo de Kaggle: zip re-comprimido con una carpeta extra y sin 'version'.
    ckpt = _torch_zip(tmp_path / "trfeplus_tn3k.pth", {"TRFE+/archive/data.pkl": STATE, "TRFE+/archive/data/0": b"\0" * 8})
    before = ckpt.read_bytes()
    with pytest.raises(RuntimeError, match="hasRecord"):
        zip_torch.load(ckpt, weights_only=True)
    assert safe_torch_load(ckpt, "cpu") == {"state_dict": {"conv.weight": [1, 2]}}
    assert zip_torch.loaded == ["repaired.pt"] and ckpt.read_bytes() == before  # original intacto


def test_zip_wrapping_a_checkpoint_is_extracted(tmp_path, zip_torch):
    inner = _torch_zip(tmp_path / "inner_src.pth", {"archive/data.pkl": STATE, "archive/version": "3\n"})
    outer = _torch_zip(tmp_path / "download.pth", {"weights/trfeplus.pth": inner.read_bytes()})
    assert safe_torch_load(outer, "cpu")["state_dict"] == {"conv.weight": [1, 2]}
    assert zip_torch.loaded == ["inner.pth"]


def test_torchscript_archive_loaded_with_jit_state_dict(tmp_path, zip_torch):
    ts = _torch_zip(tmp_path / "trfe_ts.pt", {"m/data.pkl": "{}", "m/constants.pkl": "x", "m/code/m.py": "", "m/version": "3\n"})
    assert safe_torch_load(ts, "cpu") == {"conv.weight": "jit"}
    assert zip_torch.jit_loaded == ["repaired.pt"]


def test_unrepairable_zip_raises_original_error(tmp_path, zip_torch):
    bad = _torch_zip(tmp_path / "w.pth", {"readme.txt": "no weights", "other.txt": "x"})
    assert repair_torch_archive(bad, tmp_path) is None
    with pytest.raises(RuntimeError, match="hasRecord"):
        safe_torch_load(bad, "cpu")
    plain = tmp_path / "legacy.pth"
    plain.write_bytes(b"not a zip")
    assert repair_torch_archive(plain, tmp_path) is None


def test_load_trfeplus_accepts_repaired_checkpoint(tmp_path, zip_torch, monkeypatch):
    repo = tmp_path / "TRFE-Net"
    (repo / "model").mkdir(parents=True)
    (repo / "model" / "trfeplus.py").write_text(
        "class TRFEPLUS:\n"
        "    def __init__(self, in_ch, out_ch): self.state = None\n"
        "    def load_state_dict(self, s): self.state = s\n"
        "    def to(self, d): return self\n"
        "    def eval(self): return self\n", encoding="utf-8")
    monkeypatch.delitem(sys.modules, "model", raising=False)
    monkeypatch.delitem(sys.modules, "model.trfeplus", raising=False)
    ckpt = _torch_zip(tmp_path / "trfe.pth", {"x/archive/data.pkl": json.dumps({"module.conv.weight": [3]})})
    net = thyroid_trfe.load_trfeplus(repo, ckpt, "cpu")
    assert net.state == {"conv.weight": [3]}


class _NumpyNameTorch:
    """torch falso con weights_only estricto por NOMBRE de global, como el real."""

    def __init__(self, needed: str, tuples_supported: bool = True):
        self.needed, self.tuples_supported = needed, tuples_supported
        self.allowed: set[str] = set()
        self.serialization = types.SimpleNamespace(safe_globals=self._safe_globals)

    @contextlib.contextmanager
    def _safe_globals(self, entries):
        names = set()
        for e in entries:
            if isinstance(e, tuple):
                if not self.tuples_supported:
                    raise TypeError("tuples not supported")
                names.add(e[1])
            else:
                names.add(f"{e.__module__}.{e.__name__}")
        self.allowed = names
        try:
            yield
        finally:
            self.allowed = set()

    def load(self, path, map_location=None, weights_only=None):
        if self.needed not in self.allowed:
            raise RuntimeError(f"Weights only load failed: Unsupported global: GLOBAL {self.needed}")
        return {"state_dict": {}, "r2": 0.8}


@pytest.mark.parametrize("needed", ["numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar",
                                    "numpy.core.multiarray._reconstruct"])
def test_echonet_numpy1_checkpoint_loads_with_numpy2_names(tmp_path, monkeypatch, needed):
    fake = _NumpyNameTorch(needed)
    mod = types.ModuleType("torch")
    mod.load, mod.serialization = fake.load, fake.serialization
    monkeypatch.setitem(sys.modules, "torch", mod)
    ckpt = tmp_path / "r2plus1d_18_32_2_pretrained.pt"
    ckpt.write_bytes(b"synthetic")
    before = ckpt.read_bytes()
    state, checkpoint = echonet_dynamic.load_checkpoint(ckpt, "cpu")
    assert state == {} and checkpoint["r2"] == 0.8 and ckpt.read_bytes() == before  # sin re-guardar


def test_numpy_safe_globals_cover_both_numpy_namespaces():
    from medimg_kaggle.adapters.eco_common import _numpy_safe_globals

    _, aliases = _numpy_safe_globals()
    names = {n for _, n in aliases}
    assert {"numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar",
            "numpy.core.multiarray._reconstruct", "numpy._core.multiarray._reconstruct"} <= names
