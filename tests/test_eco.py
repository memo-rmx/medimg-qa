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
from medimg_kaggle.adapters.eco_common import RestrictedWeightsError, resize_bilinear  # noqa: E402
from medimg_kaggle.adapters.echonet_dynamic import ef_category, make_clips, preprocess_video  # noqa: E402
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


@pytest.fixture
def fake_torch(monkeypatch):
    mod = types.ModuleType("torch")
    mod.no_grad = lambda: _NoGrad()
    mod.from_numpy = _T
    mod.cuda = types.SimpleNamespace(is_available=lambda: False)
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
    for k, v in tags.items():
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


def test_catalog_marks_eco_weights_restricted():
    from medimg_kaggle.catalog import get_model

    ef = get_model("echonet_dynamic")
    assert "non_commercial" in ef["license_flags"] and ef["default_enabled"] is False
    assert ef["license_source"].startswith("https://")
    thy = get_model("thyroid_tirads_model")
    assert thy["upstream_repo"].startswith("https://github.com/haifangong/")
    assert "custom" in thy["license_flags"] and thy["default_enabled"] is False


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


# --------------------------------------------------------------------------- EF


def test_echo_preprocess_and_clips():
    frames = _speckle((10, 40, 50, 3)).astype(np.float32)
    video = preprocess_video(frames)
    assert video.shape == (3, 10, 112, 112)
    assert abs(float(video.mean())) < 1e-3
    clips, starts = make_clips(video, frames=4, period=2, clip_stride=1)
    assert clips.shape == (len(starts), 3, 4, 112, 112) and list(starts) == [0, 1, 2, 3]
    # 10 < 32*2 -> zero padded to 64 frames, like upstream: starts = arange(64 - 31*2)
    short, s = make_clips(video, frames=32, period=2)
    assert short.shape[0] == 2 and list(s) == [0, 1]
    assert np.all(short[:, :, -1] == 0)
    assert ef_category(35).startswith("reduced") and ef_category(45).startswith("mildly")


def test_echo_ef_requires_opt_in_and_weights(tmp_path, monkeypatch):
    monkeypatch.delenv("MEDIMG_ALLOW_RESTRICTED_WEIGHTS", raising=False)
    monkeypatch.delenv("MEDIMG_ECHONET_WEIGHTS", raising=False)
    f = tmp_path / "cine.npy"
    np.save(f, _speckle((8, 32, 32)))
    with pytest.raises(RestrictedWeightsError):
        EchoNetDynamicAdapter().run(f, tmp_path / "out")
    with pytest.raises(RuntimeError, match="local checkpoint"):
        EchoNetDynamicAdapter().run(f, tmp_path / "out", allow_restricted_weights=True)


def test_echo_ef_module_with_mocked_model(tmp_path, fake_torch):
    f = _us_dicom(tmp_path / "a4c.dcm", _speckle((12, 48, 48)), FrameTime=33.3, BodyPartExamined="HEART")
    model = FakeEFModel(ef=35.0)
    out = run_module("eco_echo_ef", f, output_dir=tmp_path / "out", model=model, frames=4, period=2,
                     batch_size=3, order={"reported_ef": 60})
    assert out["ef_percent"] == pytest.approx(35.0)
    assert out["ef_category"].startswith("reduced")
    assert out["n_clips"] == 12 - 3 * 2
    assert all(s[1:] == (3, 4, 112, 112) for s in model.shapes)
    assert out["frame_time_ms"] == pytest.approx(33.3)
    assert any("EF discrepancy" in i for i in out["issues"])
    assert any("category differs" in i for i in out["issues"])
    saved = json.loads((tmp_path / "out" / "ef.json").read_text())
    assert saved["ef_percent"] == pytest.approx(35.0)

    agree = run_module("eco_echo_ef", f, output_dir=tmp_path / "out2", model=FakeEFModel(58.0), frames=4,
                       reported_ef=60)
    assert agree["issues"] == []


def test_echo_ef_single_frame_rejected(tmp_path, fake_torch):
    f = _us_dicom(tmp_path / "still.dcm", _speckle((32, 32)))
    with pytest.raises(ValueError, match="cine"):
        EchoNetDynamicAdapter().run(f, tmp_path / "out", model=FakeEFModel())


# --------------------------------------------------------------------------- thyroid


def test_thyroid_requires_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("MEDIMG_ALLOW_RESTRICTED_WEIGHTS", raising=False)
    f = _us_dicom(tmp_path / "thy.dcm", _speckle((64, 64)))
    with pytest.raises(RestrictedWeightsError):
        run_module("eco_thyroid_tirads", f, output_dir=tmp_path / "out")
    monkeypatch.setenv("MEDIMG_ALLOW_RESTRICTED_WEIGHTS", "1")
    with pytest.raises(RuntimeError, match="nothing is downloaded"):
        run_module("eco_thyroid_tirads", f, output_dir=tmp_path / "out")


def test_thyroid_tirads_with_mocked_trfe(tmp_path, fake_torch):
    pixels = _speckle((200, 200), mean=120)
    pixels[60:140, 80:120] = 40  # hypoechoic, taller-than-wide synthetic "nodule"
    f = _us_dicom(tmp_path / "thy.dcm", pixels, PixelSpacing=[0.2, 0.2])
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
    assert np.load(out["mask_path"]).shape == (200, 200)


def test_thyroid_partial_features_lower_bound_and_no_nodule(tmp_path, fake_torch):
    np.save(tmp_path / "img.npy", _speckle((100, 100)))
    out = run_module("eco_thyroid_tirads", tmp_path / "img.npy", output_dir=tmp_path / "o1",
                     model=FakeTrfe(box=(100, 50, 120, 170)), reported_tirads=1)
    t = out["tirads"]
    assert not t["complete"] and t["tirads"] == "TR1"  # wider-than-tall only: 0 points
    assert t["max_diameter_cm"] is None
    assert any("lower bound" in i for i in out["issues"])
    assert any("pixel spacing" in i for i in out["issues"])

    empty = run_module("eco_thyroid_tirads", tmp_path / "img.npy", output_dir=tmp_path / "o2",
                       model=FakeTrfe(box=(0, 0, 0, 0)))
    assert empty["tirads"] is None and any("no nodule" in i for i in empty["issues"])
