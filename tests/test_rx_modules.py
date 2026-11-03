"""RX P2 modules: synthetic images, mocked models, no weights, no patient data."""

from __future__ import annotations

import contextlib
import json
import math
import sys
import types

from pathlib import Path

import numpy as np
import pytest

from medimg_kaggle.adapters import get_adapter
from medimg_kaggle.adapters import rx_models
from medimg_kaggle.catalog import get_model
from medimg_kaggle.modules import get_module, registered_implementations, run_module
from medimg_kaggle.qa import rx_measurements as geo

RX_MODEL_IDS = ["rsna_bone_age", "tube_line_position", "fracture_detection_rx", "cobb_angle_rx", "leg_length_rx",
                "knee_kl_rx", "ped_acetabular_rx"]
LICENSE_ENV = ("MEDIMG_ENABLE_MODELS", "MEDIMG_ALLOW_NON_COMMERCIAL", "MEDIMG_ALLOW_GATED")

RX_MODULES = ["rx_tubes_lines", "rx_fracture", "rx_bone_age", "rx_cobb", "rx_leg_length", "rx_knee_kl",
              "rx_ped_acetabular"]


@pytest.fixture(autouse=True)
def _clean_license_env(monkeypatch):
    """The license gate reads env vars: start every test from a clean environment."""
    for name in LICENSE_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def npy_image(tmp_path):
    """Synthetic 64x48 gradient 'radiograph' saved as .npy (no real patient data)."""
    arr = np.tile(np.linspace(0, 4095, 48, dtype=np.float32), (64, 1))
    path = tmp_path / "case1.npy"
    np.save(path, arr)
    return path


@pytest.fixture
def dicom_image(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    path = tmp_path / "dx" / "img.dcm"
    path.parent.mkdir()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "DX"
    ds.PatientSex = "F"
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.Rows, ds.Columns = 20, 10
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.ImagerPixelSpacing = [0.5, 0.25]
    pixels = np.zeros((20, 10), dtype=np.uint16)
    pixels[:, 5:] = 1000
    ds.PixelData = pixels.tobytes()
    ds.save_as(path)
    _ = pydicom  # silence linters
    return path


# ------------------------------------------------------------------ registry


def test_rx_modules_registered_and_implemented():
    impls = set(registered_implementations())
    for mid in RX_MODULES:
        assert get_module(mid)["status"] == "implemented"
        assert mid in impls


def test_rx_catalog_entries_have_license_source_and_gate():
    for mid in RX_MODULES:
        for model_id in get_module(mid)["models"]:
            entry = get_model(model_id)
            assert "license_source" in entry and "default_enabled" in entry
            if {"non_commercial", "gated"} & set(entry["license_flags"]):
                assert entry["default_enabled"] is False
            assert type(get_adapter(model_id)).__name__ != "StubAdapter"


# ------------------------------------------------------------------ image io


def test_load_npy_and_resize(npy_image):
    img = rx_models.load_rx_image(npy_image)
    assert img.pixels.shape == (64, 48)
    x = rx_models.prepare_input(img, 32)
    assert x.shape == (32, 32) and 0.0 <= x.min() and x.max() <= 1.0


def test_load_dicom_monochrome1_and_spacing(dicom_image):
    img = rx_models.load_rx_image(dicom_image.parent)  # directory input
    # ImagerPixelSpacing alone is detector-plane: never treated as calibrated
    assert img.pixel_spacing_mm is None and img.spacing_source is None
    assert img.uncalibrated_spacing_mm == (0.5, 0.25)
    assert img.uncalibrated_spacing_source.startswith("ImagerPixelSpacing")
    assert img.header["PatientSex"] == "F"
    # MONOCHROME1 inverted: originally bright right half becomes dark
    assert img.pixels[:, :5].mean() > img.pixels[:, 5:].mean()


def test_resize_bilinear_identity_and_constant():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert np.allclose(rx_models.resize_bilinear(a, (3, 4)), a)
    assert np.allclose(rx_models.resize_bilinear(np.full((5, 5), 7.0), (9, 2)), 7.0)


# ------------------------------------------------------------------ geometry


def _vertebra(cx, cy, tilt_deg, w=40, h=20):
    t = math.radians(tilt_deg)
    dx, dy = math.cos(t), math.sin(t)
    ux, uy = -dy, dx  # perpendicular (pointing down in image coords)
    corners = []
    for sy in (-0.5, 0.5):
        for sx in (-0.5, 0.5):
            corners.append([cx + sx * w * dx + sy * h * ux, cy + sx * w * dy + sy * h * uy])
    return corners  # TL, TR, BL, BR


def test_cobb_angle_synthetic_curve():
    tilts = [0, 5, 10, 15, 10, 0, -10, -20, -10, 0]
    verts = [_vertebra(100, 30 * i, t) for i, t in enumerate(tilts)]
    res = geo.cobb_angle(verts)
    assert res["cobb_angle_deg"] == pytest.approx(35.0, abs=0.1)
    assert (res["upper_end_vertebra"], res["lower_end_vertebra"]) == ("V4", "V8")
    assert res["severity"].startswith("moderate")


def test_cobb_straight_spine_is_zero():
    res = geo.cobb_angle([_vertebra(0, 30 * i, 0) for i in range(17)])
    assert res["cobb_angle_deg"] == 0 and res["upper_end_vertebra"] == "T1"


def test_leg_length_with_and_without_spacing():
    lm = {"femoral_head_right": [10, 0], "ankle_right": [10, 800], "knee_right": [10, 420],
          "femoral_head_left": [90, 0], "ankle_left": [90, 760]}
    res = geo.leg_length(lm, (0.5, 0.5), threshold_mm=15)
    assert res["length_right"] == 400 and res["length_left"] == 380
    assert res["discrepancy"] == 20 and res["shorter_side"] == "left" and res["flag"]
    assert res["femur_right"] == 210 and res["tibia_right"] == 190
    px = geo.leg_length(lm)
    assert px["unit"] == "px" and px["flag"] is False


def test_acetabular_index_geometry():
    # Patient right hip is on image left. Hilgenreiner horizontal at y=100.
    lm = {"triradiate_right": [80, 100], "triradiate_left": [120, 100],
          "acetabular_roof_right": [80 - 30 * math.cos(math.radians(35)), 100 - 30 * math.sin(math.radians(35))],
          "acetabular_roof_left": [120 + 30 * math.cos(math.radians(20)), 100 - 30 * math.sin(math.radians(20))]}
    res = geo.acetabular_index(lm)
    assert res["acetabular_index_right_deg"] == pytest.approx(35, abs=0.1)
    assert res["acetabular_index_left_deg"] == pytest.approx(20, abs=0.1)
    assert res["flag_right"] and not res["flag_left"] and res["asymmetry_deg"] == pytest.approx(15, abs=0.2)


def test_decode_heatmaps_and_coords():
    hm = np.zeros((2, 8, 8), dtype=np.float32)
    hm[0, 2, 6] = 1  # y=2, x=6
    hm[1, 7, 0] = 1
    pts = rx_models.decode_landmarks(hm, (80, 160), (8, 8))
    assert pts[0] == pytest.approx([(6.5) * 20, (2.5) * 10])
    assert pts[1] == pytest.approx([0.5 * 20, 7.5 * 10])
    coords = rx_models.decode_landmarks(np.array([[0.5, 0.25]]), (80, 160), (8, 8))
    assert coords == [[80.0, 20.0]]


# ------------------------------------------------------------------ modules


def test_rx_cobb_from_sidecar(tmp_path, npy_image):
    verts = [_vertebra(100, 30 * i, t) for i, t in enumerate([0, 10, 20, 10, 0, -15, 0])]
    (tmp_path / "case1.landmarks.json").write_text(json.dumps({"vertebrae": verts}))
    out = run_module("rx_cobb", npy_image, output_dir=tmp_path / "o")
    assert out["cobb_angle_deg"] == pytest.approx(35, abs=0.1)
    assert out["landmark_source"].startswith("sidecar") and out["issues"]
    assert json.loads((tmp_path / "o" / "rx_cobb.json").read_text())["module"] == "rx_cobb"


def test_rx_leg_length_from_model_predict(tmp_path, npy_image):
    # 6 normalized (x, y) landmarks in LEG_LANDMARKS order; image is 64x48 px.
    coords = np.array([[0.2, 0.0], [0.2, 0.5], [0.2, 1.0], [0.8, 0.0], [0.8, 0.5], [0.8, 0.75]])
    out = run_module("rx_leg_length", npy_image, output_dir=tmp_path / "o",
                     predict=lambda x: coords, pixel_spacing_mm=[2.0, 2.0], threshold_mm=20,
                     enable_models=RX_MODEL_IDS)
    assert out["length_right"] == 128 and out["length_left"] == 96
    assert out["shorter_side"] == "left" and out["issues"]


def test_rx_leg_length_without_spacing_warns(tmp_path, npy_image):
    lm = {"femoral_head_right": [0, 0], "ankle_right": [0, 10], "femoral_head_left": [5, 0], "ankle_left": [5, 10]}
    out = run_module("rx_leg_length", npy_image, landmarks=lm)
    assert out["unit"] == "px" and any("pixel spacing" in i for i in out["issues"])


def test_rx_ped_acetabular_from_opts(npy_image):
    lm = {"triradiate_right": [10, 50], "triradiate_left": [40, 50],
          "acetabular_roof_right": [0, 40], "acetabular_roof_left": [50, 48]}
    out = run_module("rx_ped_acetabular", npy_image, landmarks=lm)
    assert out["acetabular_index_right_deg"] == pytest.approx(45, abs=0.1)
    assert len(out["issues"]) == 1 and "right" in out["issues"][0]


def test_landmark_module_without_any_source_explains(npy_image):
    with pytest.raises(RuntimeError, match="No weights given"):
        run_module("rx_ped_acetabular", npy_image, enable_models=RX_MODEL_IDS)


def test_rx_knee_kl(npy_image, tmp_path):
    seen = {}

    def predict(x):
        seen["shape"] = x.shape
        return np.array([0.0, 0.1, 0.2, 3.0, 0.5])

    out = run_module("rx_knee_kl", npy_image, output_dir=tmp_path, predict=predict, enable_models=RX_MODEL_IDS)
    assert seen["shape"] == (224, 224)
    assert out["kl_grade"] == 3 and out["osteoarthritis"] and out["issues"]
    assert sum(out["kl_probabilities"].values()) == pytest.approx(1, abs=1e-3)


def test_rx_tubes_lines_requires_license_opt_in(npy_image, tmp_path):
    ckpt = tmp_path / "ranzcr.pt"
    ckpt.write_bytes(b"synthetic")
    with pytest.raises(rx_models.LicenseNotAcceptedError, match="non_commercial"):
        run_module("rx_tubes_lines", npy_image, checkpoint=str(ckpt), enable_models=RX_MODEL_IDS)


def test_rx_tubes_lines_flags(npy_image, tmp_path):
    logits = np.full(11, -5.0)
    logits[rx_models.RANZCR_LABELS.index("ETT - Abnormal")] = 3.0
    logits[rx_models.RANZCR_LABELS.index("CVC - Borderline")] = 2.0
    logits[rx_models.RANZCR_LABELS.index("CVC - Normal")] = 1.0
    out = run_module("rx_tubes_lines", npy_image, output_dir=tmp_path, predict=lambda x: logits,
                     allow_non_commercial=True, enable_models=RX_MODEL_IDS)
    assert out["devices_detected"]["ETT"] and out["devices_detected"]["CVC"] and not out["devices_detected"]["NGT"]
    assert any(i.startswith("ETT possible malposition") for i in out["issues"])
    assert any(i.startswith("CVC borderline") for i in out["issues"])
    assert "non_commercial" in out["license_flags"]


def test_rx_tubes_lines_wrong_output_size(npy_image):
    with pytest.raises(ValueError, match="expected 11"):
        run_module("rx_tubes_lines", npy_image, predict=lambda x: np.zeros(3), allow_non_commercial=True,
                   enable_models=RX_MODEL_IDS)


def test_rx_bone_age_with_order_sex_and_age(npy_image, tmp_path):
    calls = {}

    def predict(img_u8, female):
        calls.update(dtype=img_u8.dtype, female=female)
        return 150.0

    out = run_module("rx_bone_age", npy_image, output_dir=tmp_path, predict=predict,
                     order={"patient_sex": "F", "age_years": 10}, enable_models=RX_MODEL_IDS)
    assert calls == {"dtype": np.uint8, "female": 1}
    assert out["bone_age_years"] == 12.5 and out["delta_months"] == 30
    assert out["issues"] and "advanced" in out["issues"][0]


def test_rx_bone_age_requires_sex(npy_image):
    with pytest.raises(ValueError, match="sex"):
        run_module("rx_bone_age", npy_image, predict=lambda *a: 100.0, enable_models=RX_MODEL_IDS)


class _FakeBoxes:
    def __init__(self):
        self.cls = np.array([3, 7])
        self.conf = np.array([0.9, 0.4])
        self.xyxy = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])


class _FakeYolo:
    def predict(self, img, conf, imgsz, verbose):
        assert img.ndim == 3 and img.shape[-1] == 3 and img.dtype == np.uint8
        return [types.SimpleNamespace(names={3: "fracture", 7: "periostealreaction"}, boxes=_FakeBoxes())]


def test_rx_fracture_with_mock_yolo(npy_image, tmp_path):
    out = run_module("rx_fracture", npy_image, output_dir=tmp_path, model=_FakeYolo(), enable_models=RX_MODEL_IDS)
    assert out["fracture_suspected"] and len(out["detections"]) == 2
    assert out["detections"][0]["label"] == "fracture" and len(out["issues"]) == 1


def test_rx_fracture_without_weights_explains(npy_image):
    with pytest.raises(RuntimeError, match="weights"):
        run_module("rx_fracture", npy_image, enable_models=RX_MODEL_IDS)


# ------------------------------------------------------------------ torch path (fake torch)


class _FakeTensor:
    def __init__(self, a):
        self.a = np.asarray(a)

    def unsqueeze(self, dim):
        return _FakeTensor(np.expand_dims(self.a, dim))

    def float(self):
        return _FakeTensor(self.a.astype(np.float32))

    def to(self, device):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


@pytest.fixture
def fake_torch(monkeypatch):
    torch = types.ModuleType("torch")
    torch.from_numpy = _FakeTensor
    torch.tensor = lambda v: _FakeTensor(np.asarray(v))
    torch.no_grad = contextlib.nullcontext
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    loaded = {}

    def jit_load(path, map_location=None):
        loaded["path"] = path

        class M:
            def eval(self):
                return self

            def __call__(self, t):
                assert t.a.shape == (1, 1, 224, 224)
                return _FakeTensor(np.array([[5.0, 0, 0, 0, 0]]))

        return M()

    torch.jit = types.SimpleNamespace(load=jit_load)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return loaded


def test_torchscript_checkpoint_path(fake_torch, npy_image, tmp_path):
    ckpt = tmp_path / "kl.pt"
    ckpt.write_bytes(b"fake")
    out = run_module("rx_knee_kl", npy_image, checkpoint=str(ckpt), enable_models=RX_MODEL_IDS)
    assert fake_torch["path"] == str(ckpt) and out["kl_grade"] == 0
    assert out["weights"].startswith("torchscript:")


def test_bone_age_hf_style_model(fake_torch, npy_image, tmp_path):
    class FakeBoneAge:
        def preprocess(self, img):
            return img[:32, :32]

        def __call__(self, x, female):
            assert x.a.shape == (1, 1, 32, 32) and female.a.tolist() == [0]
            return _FakeTensor(np.array([96.0]))

    out = run_module("rx_bone_age", npy_image, output_dir=tmp_path, model=FakeBoneAge(), sex="M",
                     enable_models=RX_MODEL_IDS)
    assert out["bone_age_months"] == 96 and out["chronological_age_months"] is None and not out["issues"]


def test_runner_has_pip_requirements_for_rx_modules():
    from pathlib import Path

    txt = (Path(__file__).resolve().parents[1] / "kaggle" / "runner_template.py").read_text()
    for mid in RX_MODULES:
        assert f'"{mid}"' in txt


def test_kaggle_runner_end_to_end_rx_ped_acetabular(tmp_path, dicom_image, monkeypatch):
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    ds_dir = tmp_path / "input" / "ds"
    ds_dir.parent.mkdir()
    dicom_image.parent.rename(ds_dir)
    lm = {"triradiate_right": [3, 10], "triradiate_left": [7, 10],
          "acetabular_roof_right": [0, 9], "acetabular_roof_left": [10, 7]}
    (ds_dir / "landmarks.json").write_text(json.dumps({"landmarks": lm}))

    monkeypatch.setenv("MEDIMG_MODULE_ID", "rx_ped_acetabular")
    monkeypatch.setenv("MEDIMG_DATASET", "ds")
    monkeypatch.setenv("MEDIMG_SKIP_PIP", "1")
    spec = importlib.util.spec_from_file_location("runner_rx", root / "kaggle" / "runner_template.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.KAGGLE_INPUT_ROOT = tmp_path / "input"
    r.KAGGLE_OUTPUT_ROOT = tmp_path / "out"
    assert r.main() == 0
    run = json.loads((tmp_path / "out" / "manifest.json").read_text())["runs"][0]
    assert run["status"] == "ok", run.get("error")
    assert run["metadata"]["flag_left"] and not run["metadata"]["flag_right"]


# ------------------------------------------------------------------ Codex review: fail-closed gates


@pytest.mark.parametrize("model_id", ["rsna_bone_age", "tube_line_position", "fracture_detection_rx",
                                      "cobb_angle_rx", "leg_length_rx", "knee_kl_rx", "ped_acetabular_rx"])
def test_default_enabled_false_enforced_for_every_rx_entry(model_id):
    entry = get_model(model_id)
    assert entry["default_enabled"] is False
    with pytest.raises(rx_models.ModelDisabledError, match="enable_models"):
        rx_models.check_license(model_id, {})
    with pytest.raises(rx_models.ModelDisabledError):  # another id does not enable this one
        rx_models.check_license(model_id, {"enable_models": ["some_other_model"]})
    if {"non_commercial", "gated"} & set(entry["license_flags"]):
        with pytest.raises(rx_models.LicenseNotAcceptedError):
            rx_models.check_license(model_id, {"enable_models": [model_id]})
        assert rx_models.check_license(model_id, {"enable_models": [model_id], "allow_non_commercial": True,
                                                  "allow_gated": True})
    else:
        assert rx_models.check_license(model_id, {"enable_models": [model_id]}) == entry["license_flags"]


def test_custom_entry_blocked_end_to_end_without_enable(npy_image, tmp_path):
    assert get_model("knee_kl_rx")["license_flags"] == ["custom"]
    ckpt = tmp_path / "kl.pt"
    ckpt.write_bytes(b"synthetic")
    with pytest.raises(rx_models.ModelDisabledError):
        run_module("rx_knee_kl", npy_image, checkpoint=str(ckpt))


def test_missing_default_enabled_follows_license_audit(monkeypatch):
    """One policy: a missing default_enabled is treated exactly as license_audit does."""
    from medimg_kaggle import catalog
    from medimg_kaggle.qa import license_audit

    entry = {"id": "x", "license_flags": ["custom"]}
    monkeypatch.setattr(catalog, "get_model", lambda mid, path=None: entry)
    monkeypatch.setattr(rx_models, "get_model", lambda mid, path=None: entry)
    assert license_audit.ensure_model_allowed("x")["default_enabled"] is True
    assert rx_models.check_license("x", {}) == ["custom"]
    entry["license_flags"] = ["non_commercial"]
    with pytest.raises(license_audit.LicenseError):
        license_audit.ensure_model_allowed("x")
    with pytest.raises(license_audit.LicenseError):
        rx_models.check_license("x", {})


def test_rx_catalog_entries_declare_default_enabled_false_explicitly():
    import yaml
    from pathlib import Path

    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "models" / "catalog" / "rx.yaml").read_text())
    by_id = {e["id"]: e for e in raw["models"]}
    for mid in RX_MODEL_IDS:
        assert by_id[mid].get("default_enabled") is False, mid


def test_manual_landmarks_need_no_model_enable(npy_image):
    lm = {"triradiate_right": [10, 50], "triradiate_left": [40, 50],
          "acetabular_roof_right": [0, 45], "acetabular_roof_left": [50, 45]}
    assert run_module("rx_ped_acetabular", npy_image, landmarks=lm)["landmark_source"] == "opts"


def test_catalog_bone_age_disabled_and_fracture_obligations_split():
    bone = get_model("rsna_bone_age")
    assert bone["default_enabled"] is False and "custom" in bone["license_flags"]
    assert bone["hf_revision"] is None and bone["artifact_sha256"] == {}
    obligations = get_model("fracture_detection_rx")["license_obligations"]
    assert obligations["weights"].startswith("MIT") and "AGPL" not in obligations["weights"]
    assert obligations["code"].startswith("AGPL-3.0") and "independent of the weights" in obligations["code"]


# ------------------------------------------------------------------ Codex review: bone age pinning


def _snapshot(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "modeling.py").write_text("class BoneAge: pass\n")
    (snap / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "modeling.BoneAge"}}))
    (snap / "model.safetensors").write_bytes(b"\x00weights")
    (snap / "README.md").write_text("card")  # not code/weights: not required to be pinned
    (snap / ".cache").mkdir()
    (snap / ".cache" / "x.json").write_text("{}")  # hub metadata is ignored
    hashes = {n: rx_models.sha256_file(snap / n) for n in ("modeling.py", "config.json", "model.safetensors")}
    return snap, hashes


def test_verify_snapshot_ok_and_failures(tmp_path):
    snap, hashes = _snapshot(tmp_path)
    assert rx_models.verify_snapshot(snap, hashes) == hashes
    with pytest.raises(rx_models.ArtifactIntegrityError, match="no artifact_sha256"):
        rx_models.verify_snapshot(snap, {})
    with pytest.raises(rx_models.ArtifactIntegrityError, match="mismatch"):
        rx_models.verify_snapshot(snap, {**hashes, "modeling.py": "0" * 64})
    with pytest.raises(rx_models.ArtifactIntegrityError, match="missing"):
        rx_models.verify_snapshot(snap, {**hashes, "extra.bin": "0" * 64})
    (snap / "evil.py").write_text("import os")
    with pytest.raises(rx_models.ArtifactIntegrityError, match="unpinned"):
        rx_models.verify_snapshot(snap, hashes)


def test_verify_snapshot_rejects_cross_repo_auto_map(tmp_path):
    snap, hashes = _snapshot(tmp_path)
    (snap / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "other/repo--modeling.X"}}))
    hashes["config.json"] = rx_models.sha256_file(snap / "config.json")
    with pytest.raises(rx_models.ArtifactIntegrityError, match="another repo"):
        rx_models.verify_snapshot(snap, hashes)


@pytest.mark.parametrize("revision", [None, "main", "v1.0", "abc123", "g" * 40])
def test_bone_age_rejects_unpinned_revision(npy_image, revision):
    with pytest.raises(ValueError, match="40-character commit SHA"):
        run_module("rx_bone_age", npy_image, sex="F", revision=revision, enable_models=RX_MODEL_IDS)


def test_bone_age_rejects_missing_hashes(npy_image):
    with pytest.raises(rx_models.ArtifactIntegrityError, match="artifact_sha256"):
        run_module("rx_bone_age", npy_image, sex="F", revision="a" * 40, enable_models=RX_MODEL_IDS)


@pytest.fixture
def fake_hub(monkeypatch, tmp_path, fake_torch):
    snap, hashes = _snapshot(tmp_path)
    calls = {}

    def snapshot_download(repo, revision=None, local_dir=None):
        calls["download"] = (repo, revision)
        return str(snap)

    class FakeModel:
        def eval(self):
            return self

        def preprocess(self, img):
            return img[:8, :8]

        def __call__(self, x, female):
            return _FakeTensor(np.array([120.0]))

    class AutoModel:
        @staticmethod
        def from_pretrained(path, **kw):
            calls["load"] = (path, kw)
            return FakeModel()

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoModel=AutoModel))
    return snap, hashes, calls


def test_bone_age_pinned_and_verified_load(npy_image, tmp_path, fake_hub):
    snap, hashes, calls = fake_hub
    sha = "0123456789abcdef0123456789abcdef01234567"
    out = run_module("rx_bone_age", npy_image, output_dir=tmp_path / "o", sex="F", revision=sha,
                     artifact_sha256=hashes, enable_models=RX_MODEL_IDS)
    assert calls["download"] == ("ianpan/bone-age", sha)
    path, kw = calls["load"]
    assert path == str(snap) and kw == {"trust_remote_code": True, "local_files_only": True}
    assert out["bone_age_months"] == 120 and out["weights"] == f"hf:ianpan/bone-age@{sha}"


def test_bone_age_tampered_snapshot_never_loaded(npy_image, fake_hub):
    snap, hashes, calls = fake_hub
    (snap / "modeling.py").write_text("import os; os.system('x')\n")
    with pytest.raises(rx_models.ArtifactIntegrityError, match="mismatch"):
        run_module("rx_bone_age", npy_image, sex="F", revision="b" * 40, artifact_sha256=hashes,
                   enable_models=RX_MODEL_IDS)
    assert "load" not in calls


# ------------------------------------------------------------------ Codex review: spacing calibration


def _ds(**kw):
    return types.SimpleNamespace(**kw)


def test_spacing_classification():
    cal = rx_models._spacing(_ds(PixelSpacing=[0.2, 0.2], PixelSpacingCalibrationType="GEOMETRY"))
    assert cal["calibrated"] == (0.2, 0.2) and "GEOMETRY" in cal["calibrated_source"]
    plain = rx_models._spacing(_ds(PixelSpacing=[0.2, 0.2], ImagerPixelSpacing=[0.2, 0.2]))
    assert plain["calibrated"] is None and plain["uncalibrated"] == (0.2, 0.2)
    imager = _ds(ImagerPixelSpacing=[0.24, 0.24], EstimatedRadiographicMagnificationFactor=1.2)
    assert rx_models._spacing(imager)["calibrated"] is None
    est = rx_models._spacing(imager, accept_estimated_magnification=True)
    assert est["calibrated"] == pytest.approx((0.2, 0.2))
    assert rx_models._spacing(_ds(ImagerPixelSpacing=[0, 0.1]))["uncalibrated"] is None


def test_leg_length_imager_spacing_only_is_not_assessable(dicom_image):
    lm = {"femoral_head_right": [2, 0], "ankle_right": [2, 19], "femoral_head_left": [8, 0], "ankle_left": [8, 5]}
    (dicom_image.parent / "landmarks.json").write_text(json.dumps({"landmarks": lm}))
    out = run_module("rx_leg_length", dicom_image.parent, threshold_mm=1)
    assert out["assessment"] == "not_assessable" and out["flag"] is False and out["unit"] == "px"
    assert "ImagerPixelSpacing" in out["not_assessable_reason"]
    assert out["uncalibrated_spacing_mm"] == [0.5, 0.25] and out["pixel_spacing_mm"] is None
    assert not any("discrepancy" in i and "mm (" in i for i in out["issues"])


def test_leg_length_explicit_calibrated_spacing_is_assessed(dicom_image):
    lm = {"femoral_head_right": [2, 0], "ankle_right": [2, 19], "femoral_head_left": [8, 0], "ankle_left": [8, 5]}
    out = run_module("rx_leg_length", dicom_image.parent, landmarks=lm, pixel_spacing_mm=[2.0, 2.0])
    assert out["assessment"] == "assessed" and out["flag"] and out["discrepancy"] == 28
    assert out["spacing_source"] == "explicit calibrated spacing"


def test_leg_length_model_path_uses_only_calibrated_header(dicom_image):
    coords = np.array([[0.2, 0.0], [0.2, 0.5], [0.2, 1.0], [0.8, 0.0], [0.8, 0.5], [0.8, 0.5]])
    out = run_module("rx_leg_length", dicom_image.parent, predict=lambda x: coords, enable_models=RX_MODEL_IDS)
    assert out["assessment"] == "not_assessable" and out["pixel_spacing_mm"] is None


# ------------------------------------------------------------------ Codex review 2: unified gate, no paths


def test_gate_errors_are_common_license_error():
    assert issubclass(rx_models.ModelDisabledError, rx_models.LicenseError)
    assert issubclass(rx_models.LicenseNotAcceptedError, rx_models.LicenseError)
    assert issubclass(rx_models.LicenseError, PermissionError)


def test_gate_enabled_by_env_vars(monkeypatch):
    with pytest.raises(rx_models.ModelDisabledError):
        rx_models.check_license("knee_kl_rx", {})
    monkeypatch.setenv("MEDIMG_ENABLE_MODELS", "cobb_angle_rx, knee_kl_rx")
    assert rx_models.check_license("knee_kl_rx", {}) == ["custom"]
    assert rx_models.check_license("cobb_angle_rx", {}) == ["custom"]
    with pytest.raises(rx_models.ModelDisabledError):
        rx_models.check_license("leg_length_rx", {})
    # explicit kwarg overrides the env var
    with pytest.raises(rx_models.ModelDisabledError):
        rx_models.check_license("knee_kl_rx", {"enable_models": []})


@pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
def test_allow_non_commercial_env_var(monkeypatch, value):
    monkeypatch.setenv("MEDIMG_ENABLE_MODELS", "tube_line_position")
    with pytest.raises(rx_models.LicenseNotAcceptedError, match="allow_non_commercial"):
        rx_models.check_license("tube_line_position", {})
    monkeypatch.setenv("MEDIMG_ALLOW_NON_COMMERCIAL", value)
    assert "non_commercial" in rx_models.check_license("tube_line_position", {})
    with pytest.raises(rx_models.LicenseNotAcceptedError):  # explicit False beats the env var
        rx_models.check_license("tube_line_position", {"allow_non_commercial": False})


def test_allow_gated_kwarg_and_env(monkeypatch):
    from medimg_kaggle import catalog

    entry = {"id": "g", "license_flags": ["gated"], "default_enabled": False}
    monkeypatch.setattr(catalog, "get_model", lambda mid, path=None: entry)
    monkeypatch.setattr(rx_models, "get_model", lambda mid, path=None: entry)
    with pytest.raises(rx_models.LicenseNotAcceptedError, match="allow_gated"):
        rx_models.check_license("g", {"enable_models": ["g"], "allow_non_commercial": True})
    assert rx_models.check_license("g", {"enable_models": ["g"], "allow_gated": True}) == ["gated"]
    monkeypatch.setenv("MEDIMG_ENABLE_MODELS", "g")
    monkeypatch.setenv("MEDIMG_ALLOW_GATED", "1")
    assert rx_models.check_license("g", {}) == ["gated"]


def test_old_option_names_no_longer_enable(npy_image, monkeypatch):
    with pytest.raises(rx_models.ModelDisabledError):
        rx_models.check_license("knee_kl_rx", {"enable_model": True, "accept_license": True})
    with pytest.raises(rx_models.LicenseNotAcceptedError):
        rx_models.check_license("tube_line_position", {"enable_models": ["tube_line_position"],
                                                       "accept_license": True})
    monkeypatch.setenv("MEDIMG_ENABLE_MODEL", "knee_kl_rx")  # old-style singular name: ignored
    ckpt = npy_image.parent / "kl.pt"
    ckpt.write_bytes(b"synthetic")
    with pytest.raises(rx_models.ModelDisabledError):
        run_module("rx_knee_kl", npy_image, checkpoint=str(ckpt), enable_model=True, accept_license=True)


def test_run_module_enabled_via_env(fake_torch, npy_image, tmp_path, monkeypatch):
    ckpt = tmp_path / "kl.pt"
    ckpt.write_bytes(b"synthetic")
    with pytest.raises(rx_models.ModelDisabledError):
        run_module("rx_knee_kl", npy_image, output_dir=tmp_path / "o", checkpoint=str(ckpt))
    monkeypatch.setenv("MEDIMG_ENABLE_MODELS", "knee_kl_rx")
    out = run_module("rx_knee_kl", npy_image, output_dir=tmp_path / "o", checkpoint=str(ckpt))
    assert out["kl_grade"] == 0


def test_weights_id_stable_and_path_free(tmp_path):
    d1, d2 = tmp_path / "Garcia_Juan_case" / "a", tmp_path / "other"
    d1.mkdir(parents=True)
    d2.mkdir()
    (d1 / "secret_ckpt_name.pt").write_bytes(b"synthetic weights" * 1000)
    (d2 / "renamed.pt").write_bytes(b"synthetic weights" * 1000)
    a = rx_models.weights_id("torchscript", "knee_kl_rx", d1 / "secret_ckpt_name.pt")
    assert a == rx_models.weights_id("torchscript", "knee_kl_rx", d1 / "secret_ckpt_name.pt")
    assert a == rx_models.weights_id("torchscript", "knee_kl_rx", d2 / "renamed.pt")  # content, not name
    assert a.startswith("torchscript:knee_kl_rx:sha256-") and len(a.rsplit("-", 1)[1]) == 16
    (d2 / "renamed.pt").write_bytes(b"different")
    assert a != rx_models.weights_id("torchscript", "knee_kl_rx", d2 / "renamed.pt")
    assert "secret" not in a and "Garcia" not in a


def test_torchscript_result_contains_no_checkpoint_path(fake_torch, npy_image, tmp_path):
    ckpt_dir = tmp_path / "Doe_Jane_weights_dir"
    ckpt_dir.mkdir()
    ckpt = ckpt_dir / "private_kl_checkpoint.pt"
    ckpt.write_bytes(b"fake")
    out = run_module("rx_knee_kl", npy_image, output_dir=tmp_path / "o", checkpoint=str(ckpt),
                     enable_models=["knee_kl_rx"])
    out.pop("output_path")  # output location chosen by the caller, not the checkpoint
    dumped = json.dumps(out)
    for needle in (str(ckpt), str(ckpt_dir), "Doe_Jane_weights_dir", "private_kl_checkpoint", str(tmp_path)):
        assert needle not in dumped
    assert out["weights"] == rx_models.weights_id("torchscript", "knee_kl_rx", ckpt)
    assert out["weights"].startswith("torchscript:knee_kl_rx:sha256-")
    on_disk = (tmp_path / "o" / "rx_knee_kl.json").read_text()
    assert "private_kl_checkpoint" not in on_disk and "Doe_Jane" not in on_disk


def test_landmark_model_result_contains_no_checkpoint_path(fake_torch, npy_image, tmp_path):
    import torch

    coords = np.array([[0.1, 0.5], [0.0, 0.4], [0.9, 0.5], [1.0, 0.45]])

    class LM:
        def eval(self):
            return self

        def __call__(self, t):
            return _FakeTensor(coords)

    torch.jit = types.SimpleNamespace(load=lambda path, map_location=None: LM())
    ckpt = tmp_path / "Doe_Jane_lm" / "landmarks_private.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"lm")
    out = run_module("rx_ped_acetabular", npy_image, output_dir=tmp_path / "o", checkpoint=str(ckpt),
                     enable_models=["ped_acetabular_rx"])
    out.pop("output_path")
    dumped = json.dumps(out)
    assert "landmarks_private" not in dumped and "Doe_Jane" not in dumped and str(tmp_path) not in dumped
    assert out["landmark_source"] == rx_models.weights_id("torchscript", "ped_acetabular_rx", ckpt)
    side = json.loads((tmp_path / "o" / "ped_acetabular_rx_landmarks.json").read_text())
    assert "landmarks_private" not in json.dumps(side)


def test_yolo_result_contains_no_weights_path(npy_image, tmp_path, monkeypatch):
    weights = tmp_path / "Doe_Jane_yolo" / "wrist_private.pt"
    weights.parent.mkdir()
    weights.write_bytes(b"yolo synthetic")
    fake = types.ModuleType("ultralytics")
    fake.YOLO = lambda path: _FakeYolo()
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    out = run_module("rx_fracture", npy_image, output_dir=tmp_path / "o", weights=str(weights),
                     enable_models=["fracture_detection_rx"])
    out.pop("output_path")
    dumped = json.dumps(out)
    assert "wrist_private" not in dumped and "Doe_Jane" not in dumped and str(tmp_path) not in dumped
    assert out["weights"] == rx_models.weights_id("yolo", "fracture_detection_rx", weights)


def test_sidecar_source_has_no_file_name(tmp_path):
    img = tmp_path / "Doe_Jane_1970.npy"
    np.save(img, np.zeros((20, 20), dtype=np.float32))
    lm = {"triradiate_right": [3, 10], "triradiate_left": [7, 10],
          "acetabular_roof_right": [0, 9], "acetabular_roof_left": [10, 7]}
    (tmp_path / "Doe_Jane_1970.landmarks.json").write_text(json.dumps({"landmarks": lm}))
    out = run_module("rx_ped_acetabular", img, output_dir=tmp_path / "o")
    out.pop("output_path")
    assert out["landmark_source"] == "sidecar" and "Doe_Jane" not in json.dumps(out)


def test_error_messages_have_no_paths(fake_torch, tmp_path):
    missing = tmp_path / "Doe_Jane" / "nothing.pt"
    with pytest.raises(FileNotFoundError) as e1:
        rx_models.load_torchscript(missing, "cpu")
    assert "Doe_Jane" not in str(e1.value)
    with pytest.raises(FileNotFoundError) as e2:
        rx_models.load_rx_image(missing)
    assert "Doe_Jane" not in str(e2.value)
    snap = tmp_path / "Doe_Jane_snapshot"
    snap.mkdir()
    (snap / "model.safetensors").write_bytes(b"x")
    with pytest.raises(rx_models.ArtifactIntegrityError) as e3:
        rx_models.verify_snapshot(snap, {"model.safetensors": "0" * 64})
    assert "Doe_Jane" not in str(e3.value)


# ------------------------------------------------------------------ Codex review 3: one policy, gate on use


def test_rx_gate_is_license_audit():
    from medimg_kaggle.qa import license_audit

    assert rx_models.LicenseError is license_audit.LicenseError
    assert rx_models.ModelDisabledError is license_audit.LicenseError
    assert rx_models.LicenseNotAcceptedError is license_audit.LicenseError


def test_rx_modules_declare_license_gate_on_use():
    from medimg_kaggle.modules import license_gate_mode

    for mid in RX_MODULES:
        assert license_gate_mode(get_module(mid)) == "on_use", mid
    assert license_gate_mode(get_module("rx_chest")) == "upfront"
    assert license_gate_mode({"id": "x"}) == "upfront"
    from medimg_kaggle.modules import ModuleError

    with pytest.raises(ModuleError):
        license_gate_mode({"id": "x", "license_gate": "later"})


def test_run_module_forwards_license_opts_to_on_use_module(fake_torch, npy_image, tmp_path):
    """Regression: run_module used to pop the options, so the RX gate never saw them."""
    import torch

    class M:
        def eval(self):
            return self

        def __call__(self, t):
            return _FakeTensor(np.zeros((1, 11)))

    torch.jit = types.SimpleNamespace(load=lambda path, map_location=None: M())
    ckpt = tmp_path / "ranzcr.pt"
    ckpt.write_bytes(b"synthetic")
    with pytest.raises(rx_models.ModelDisabledError, match="default_enabled"):
        run_module("rx_tubes_lines", npy_image, output_dir=tmp_path / "o", checkpoint=str(ckpt))
    with pytest.raises(rx_models.LicenseNotAcceptedError, match="non_commercial"):
        run_module("rx_tubes_lines", npy_image, output_dir=tmp_path / "o", checkpoint=str(ckpt),
                   enable_models=["tube_line_position"])
    out = run_module("rx_tubes_lines", npy_image, output_dir=tmp_path / "o", checkpoint=str(ckpt),
                     enable_models=["tube_line_position"], allow_non_commercial=True, allow_gated=False)
    assert out["weights"].startswith("torchscript:tube_line_position:sha256-")
    assert "non_commercial" in out["license_flags"]


def test_run_module_on_use_env_vars(fake_torch, npy_image, tmp_path, monkeypatch):
    import torch

    class M:
        def eval(self):
            return self

        def __call__(self, t):
            return _FakeTensor(np.zeros((1, 11)))

    torch.jit = types.SimpleNamespace(load=lambda path, map_location=None: M())
    ckpt = tmp_path / "ranzcr.pt"
    ckpt.write_bytes(b"synthetic")
    monkeypatch.setenv("MEDIMG_ENABLE_MODELS", "tube_line_position")
    with pytest.raises(rx_models.LicenseNotAcceptedError):
        run_module("rx_tubes_lines", npy_image, output_dir=tmp_path / "o", checkpoint=str(ckpt))
    monkeypatch.setenv("MEDIMG_ALLOW_NON_COMMERCIAL", "true")
    out = run_module("rx_tubes_lines", npy_image, output_dir=tmp_path / "o", checkpoint=str(ckpt))
    assert out["weights"].startswith("torchscript:tube_line_position:sha256-")


def test_no_inference_needs_no_license(tmp_path, npy_image):
    """Sidecar/manual landmarks or an injected model: the catalog weights are not used, no gate."""
    lm = {"triradiate_right": [3, 10], "triradiate_left": [7, 10],
          "acetabular_roof_right": [0, 9], "acetabular_roof_left": [10, 7]}
    (tmp_path / "case1.landmarks.json").write_text(json.dumps({"landmarks": lm}))
    assert run_module("rx_ped_acetabular", npy_image, output_dir=tmp_path / "o")["landmark_source"] == "sidecar"
    assert run_module("rx_ped_acetabular", npy_image, landmarks=lm)["landmark_source"] == "opts"
    # injected model / predict callable: not the catalog weights
    out = run_module("rx_knee_kl", npy_image, output_dir=tmp_path / "k", predict=lambda x: np.array([5.0, 0, 0, 0, 0]))
    assert out["weights"] == "predict-callable"
    out = run_module("rx_tubes_lines", npy_image, output_dir=tmp_path / "t", predict=lambda x: np.zeros(11))
    assert out["weights"] == "predict-callable"


def test_hf_bone_age_gated_before_download(npy_image, monkeypatch):
    called = []
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda *a, **k: called.append(1)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    with pytest.raises(rx_models.ModelDisabledError):
        run_module("rx_bone_age", npy_image, sex="F", revision="a" * 40, artifact_sha256={"x.py": "0" * 64})
    assert not called


def test_yolo_gated_before_loading(npy_image, tmp_path, monkeypatch):
    loaded = []
    fake = types.ModuleType("ultralytics")
    fake.YOLO = lambda path: loaded.append(path)
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    w = tmp_path / "w.pt"
    w.write_bytes(b"synthetic")
    with pytest.raises(rx_models.ModelDisabledError):
        run_module("rx_fracture", npy_image, weights=str(w))
    assert not loaded


def test_runner_on_use_module_skips_upfront_gate_and_marks_blocked_cases(tmp_path, dicom_image, monkeypatch):
    import importlib.util
    from pathlib import Path

    from medimg_kaggle import modules
    from medimg_kaggle.qa.license_audit import LicenseError

    root = Path(__file__).resolve().parents[1]
    ds = tmp_path / "input" / "ds"
    ds.parent.mkdir(parents=True)
    dicom_image.parent.rename(ds)
    monkeypatch.setenv("MEDIMG_MODULE_ID", "rx_knee_kl")
    monkeypatch.setenv("MEDIMG_DATASET", "ds")
    monkeypatch.setenv("MEDIMG_SKIP_PIP", "1")
    spec = importlib.util.spec_from_file_location("runner_rx_gate", root / "kaggle" / "runner_template.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.KAGGLE_INPUT_ROOT = tmp_path / "input"
    r.KAGGLE_OUTPUT_ROOT = tmp_path / "out"
    assert r.license_gate() is None  # on_use: not refused up front (default_enabled false otherwise blocks)

    def refuse(*a, **k):
        raise LicenseError("model 'knee_kl_rx' is blocked by default")

    monkeypatch.setattr(modules, "run_module", refuse)
    assert r.main() == 4
    run = json.loads((tmp_path / "out" / "manifest.json").read_text())["runs"][0]
    assert run["status"] == "blocked_by_license" and run["error_type"] == "LicenseError"


def test_runner_upfront_gate_unchanged_for_raw_rx_model(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("MEDIMG_MODULE_ID", "")
    monkeypatch.setenv("MEDIMG_MODEL_ID", "knee_kl_rx")
    monkeypatch.setenv("MEDIMG_DATASET", "ds")
    spec = importlib.util.spec_from_file_location("runner_rx_raw", root / "kaggle" / "runner_template.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.KAGGLE_OUTPUT_ROOT = tmp_path / "out"
    assert r.main() == 4  # blocked before installing any dependency
    assert json.loads((tmp_path / "out" / "manifest.json").read_text())["status"] == "blocked_by_license"


# ------------------------------------------------------------------ export allowlist


def _export(module_id, out, output_dir, replacements=None):
    from medimg_kaggle.qa import export

    return export.export_structured(out, export.schema_for(module_id=module_id), output_dir=output_dir,
                                    replacements=replacements)


def _all_rx_outputs(tmp_path, npy_image, fake_torch):
    outs = {}
    logits = np.full(11, -5.0)
    logits[0] = 3.0
    outs["rx_tubes_lines"] = run_module("rx_tubes_lines", npy_image, output_dir=tmp_path / "t", predict=lambda x: logits)
    outs["rx_fracture"] = run_module("rx_fracture", npy_image, output_dir=tmp_path / "f", model=_FakeYolo())
    outs["rx_bone_age"] = run_module("rx_bone_age", npy_image, output_dir=tmp_path / "b", predict=lambda *a: 100.0,
                                     sex="F", age_years=10)
    ckpt = tmp_path / "kl.pt"
    ckpt.write_bytes(b"synthetic")
    outs["rx_knee_kl"] = run_module("rx_knee_kl", npy_image, output_dir=tmp_path / "k", checkpoint=str(ckpt),
                                    enable_models=["knee_kl_rx"])
    verts = [_vertebra(100, 30 * i, t) for i, t in enumerate([0, 10, 20, 10, 0, -15, 0])]
    outs["rx_cobb"] = run_module("rx_cobb", npy_image, output_dir=tmp_path / "c", landmarks=verts)
    lm = {"femoral_head_right": [0, 0], "knee_right": [0, 5], "ankle_right": [0, 10],
          "femoral_head_left": [5, 0], "knee_left": [5, 5], "ankle_left": [5, 9]}
    outs["rx_leg_length"] = run_module("rx_leg_length", npy_image, output_dir=tmp_path / "l", landmarks=lm)
    outs["rx_leg_length_mm"] = run_module("rx_leg_length", npy_image, output_dir=tmp_path / "l2", landmarks=lm,
                                          pixel_spacing_mm=[0.5, 0.5])
    hip = {"triradiate_right": [10, 50], "triradiate_left": [40, 50],
           "acetabular_roof_right": [0, 40], "acetabular_roof_left": [50, 48]}
    outs["rx_ped_acetabular"] = run_module("rx_ped_acetabular", npy_image, output_dir=tmp_path / "p", landmarks=hip)
    return outs


def test_every_rx_module_output_passes_allowlist(tmp_path, npy_image, fake_torch):
    from medimg_kaggle.qa import export

    for key, out in _all_rx_outputs(tmp_path, npy_image, fake_torch).items():
        mid = key.removesuffix("_mm")
        assert mid in export.MODULE_SCHEMAS, mid
        out_dir = Path(out["output_path"]).parent
        clean, redacted = _export(mid, out, out_dir)
        assert redacted == 0, (key, clean)
        assert clean["output_path"] == f"{mid}.json"
        assert export.REDACTED not in json.dumps(clean)


def test_rx_allowlist_redacts_injected_path_and_uid(tmp_path, npy_image, fake_torch):
    outs = _all_rx_outputs(tmp_path, npy_image, fake_torch)
    out = dict(outs["rx_knee_kl"])
    out["weights"] = "torchscript:/home/x/Doe_Jane/kl.pt"
    out["landmark_path"] = "/kaggle/input/ds/Doe_Jane.npy"
    out["issues"] = ["seen 1.2.840.113619.2.55.3.604688119.971.1"]
    clean, redacted = _export("rx_knee_kl", out, Path(out["output_path"]).parent)
    dumped = json.dumps(clean)
    assert redacted >= 2 and "Doe_Jane" not in dumped and "1.2.840.113619" not in dumped
    cobb = dict(outs["rx_cobb"], landmark_source="sidecar:Doe_Jane.landmarks.json", output_path="/etc/passwd")
    clean, redacted = _export("rx_cobb", cobb, Path(outs["rx_cobb"]["output_path"]).parent)
    assert redacted == 2 and "Doe_Jane" not in json.dumps(clean) and "passwd" not in json.dumps(clean)


def test_rx_adapter_schemas_declared_and_pass(tmp_path, npy_image):
    from medimg_kaggle.qa import export

    for mid in RX_MODEL_IDS:
        assert mid in export.ADAPTER_SCHEMAS, mid
    res = get_adapter("knee_kl_rx").run(npy_image, tmp_path, predict=lambda x: np.array([0, 0, 5.0, 0, 0]))
    clean, redacted = export.export_structured(res.metadata, export.schema_for(model_id="knee_kl_rx"),
                                               output_dir=tmp_path)
    assert redacted == 0 and clean["kl_grade"] == 2
    res = get_adapter("leg_length_rx").run(npy_image, tmp_path, predict=lambda x: np.array([[0.1, 0.2]] * 6))
    clean, redacted = export.export_structured(res.metadata, export.schema_for(model_id="leg_length_rx"),
                                               output_dir=tmp_path)
    assert redacted == 0 and len(clean["landmarks"]) == 6
