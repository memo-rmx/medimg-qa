"""Tests for the MG (mammography) modules.

Only synthetic DICOMs and mocked torch/upstream models are used: no real
patient data, no weight downloads, no network.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pydicom = pytest.importorskip("pydicom")

from medimg_kaggle.adapters import MgDensityAdapter, MgMassCalcAdapter, get_adapter  # noqa: E402
from medimg_kaggle.adapters.mg_mass_calc_adapter import saliency_regions  # noqa: E402
from medimg_kaggle.mcp_server import run_qa_impl  # noqa: E402
from medimg_kaggle.modules import get_module, run_module  # noqa: E402
from medimg_kaggle.qa import mg_common, mg_qa  # noqa: E402


# --- fakes ------------------------------------------------------------------


class FakeTensor:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    @property
    def shape(self):
        return self.a.shape

    def to(self, *_):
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


def _fake_torch(loaded=None):
    t = types.ModuleType("torch")
    t.Tensor = FakeTensor
    t.no_grad = lambda: _NoGrad()
    t.device = lambda name: types.SimpleNamespace(type=name)
    t.load = lambda path, **kw: (loaded.append((path, kw)) if loaded is not None else None) or {"w": 1}
    return t


@pytest.fixture
def fake_torch(monkeypatch):
    loaded: list = []
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(loaded))
    return loaded


class FakeDensityModel:
    def __init__(self, probs=(0.1, 0.2, 0.6, 0.1)):
        self.probs = probs
        self.inputs = None

    def eval(self):
        return self

    def __call__(self, x):
        self.inputs = x
        return FakeTensor([self.probs])


class FakeGMIC:
    """Returns fixed probabilities and a saliency blob at a given cam position."""

    def __init__(self, blob=(10, 5), probs=(0.3, 0.7), size=(4, 3)):
        self.blob, self.probs, self.size = blob, probs, size
        self.calls = []

    def eval(self):
        return self

    def __call__(self, x):
        self.calls.append(x.shape)
        sal = np.zeros((1, 2, 46, 30), dtype=np.float32)
        y, xx = self.blob
        sal[0, 1, y:y + self.size[0], xx:xx + self.size[1]] = 0.9
        self.saliency_map = FakeTensor(sal)
        return FakeTensor([self.probs])


def _mg_dcm(path: Path, lat: str, view: str, shape=(64, 48), value=1000, photometric="MONOCHROME2", modality="MG"):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = modality
    ds.ImageLaterality = lat
    ds.ViewPosition = view
    ds.Rows, ds.Columns = shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    arr = np.zeros(shape, dtype=np.uint16)
    # synthetic "breast": bright block on the chest-wall side
    if lat == "L":
        arr[8:56, :30] = value
    else:
        arr[8:56, -30:] = value
    ds.PixelData = arr.tobytes()
    ds.save_as(path)
    return path


def _study(root: Path, views=mg_common.VIEWS, **kw) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for v in views:
        lat, pos = v.split("-")
        _mg_dcm(root / f"{v}.dcm", lat, pos, **kw)
    return root


# --- mg_common ----------------------------------------------------------------


def test_load_study_identifies_views_and_inverts_monochrome1(tmp_path):
    study = _study(tmp_path / "s")
    _mg_dcm(tmp_path / "s" / "zz_ct.dcm", "L", "CC", modality="CT")  # ignored: not MG
    views = mg_common.load_study(study)
    assert set(views) == set(mg_common.VIEWS)
    assert views["L-CC"].pixels.max() == 1000

    inv = _mg_dcm(tmp_path / "m1.dcm", "R", "CC", photometric="MONOCHROME1")
    v = mg_common.load_study(inv, required=("R-CC",))["R-CC"].pixels
    assert v[0, 0] == 1000 and v[20, -1] == 0  # background became bright, breast dark


def test_load_study_missing_views(tmp_path):
    study = _study(tmp_path / "s", views=("L-CC", "R-CC"))
    with pytest.raises(mg_common.MgInputError, match="L-MLO"):
        mg_common.load_study(study)


def test_resize_bbox_standardize():
    img = np.zeros((10, 8), dtype=np.float32)
    img[2:6, 1:4] = 5
    assert mg_common.breast_bbox(img) == (2, 1, 6, 4)
    r = mg_common.resize(img, (20, 16))
    assert r.shape == (20, 16) and r.max() == pytest.approx(5)
    s = mg_common.standardize(img)
    assert abs(float(s.mean())) < 1e-5 and float(s.std()) == pytest.approx(1, rel=1e-4)


def test_license_gate_refuses_non_commercial():
    assert mg_common.check_model_license("mg_density_model")["license_flags"] == ["none"]
    with pytest.raises(mg_common.LicenseRestrictedError, match="non_commercial"):
        mg_common.check_model_license("mammo_clip")
    assert mg_common.check_model_license("mammo_clip", allow_restricted=True)["id"] == "mammo_clip"


def test_resolve_repo_requires_explicit_clone(tmp_path, monkeypatch):
    monkeypatch.delenv("MEDIMG_NYU_DENSITY_REPO", raising=False)
    monkeypatch.delenv("MEDIMG_MG_AUTO_CLONE", raising=False)
    with pytest.raises(RuntimeError, match="git clone"):
        mg_common.resolve_repo({"clone_dir": tmp_path / "none"}, "MEDIMG_NYU_DENSITY_REPO", "https://x/y", "y")
    calls = []
    monkeypatch.setattr(mg_common.subprocess, "check_call", lambda cmd: calls.append(cmd))
    dest = mg_common.resolve_repo({"clone_dir": tmp_path / "c", "auto_clone": True}, "E", "https://x/y", "y")
    assert calls == [["git", "clone", "--depth", "1", "https://x/y", str(tmp_path / "c")]]
    assert dest == tmp_path / "c"


# --- mg_density ----------------------------------------------------------------


def test_registry_and_adapters():
    for mid in ("mg_density", "mg_mass_calc", "mg_prior_comparison"):
        assert get_module(mid)["status"] == "implemented"
        assert run_qa_impl(mid, "x")["implemented"]
    assert isinstance(get_adapter("mg_density_model"), MgDensityAdapter)
    assert isinstance(get_adapter("mg_mass_calc_model"), MgMassCalcAdapter)


def test_mg_density_cnn_with_mocked_model(tmp_path, fake_torch):
    study = _study(tmp_path / "s")
    model = FakeDensityModel()
    out = run_module("mg_density", study, output_dir=tmp_path / "out", model=model, order=None)
    assert out["birads_density"] == "c" and out["dense_breast"] is True
    assert set(model.inputs) == set(mg_common.VIEWS)
    assert model.inputs["L-CC"].shape == (1, 1, 2600, 2000)
    saved = json.loads(Path(out["output_path"]).read_text())
    assert saved["probabilities"]["c"] == pytest.approx(0.6)


def test_mg_density_histogram_via_fake_upstream_repo(tmp_path, fake_torch, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "models_torch.py").write_text(
        "class _M:\n"
        "    def __init__(self, *a, **k): self.state = None\n"
        "    def load_state_dict(self, s): self.state = s\n"
        "    def to(self, d): return self\n"
        "    def eval(self): return self\n"
        "    def __call__(self, x):\n"
        "        import torch\n"
        "        assert x.shape == (1, 200)\n"
        "        return torch.Tensor([[0.7, 0.2, 0.05, 0.05]])\n"
        "BaselineBreastModel = _M\n"
        "BaselineHistogramModel = _M\n"
    )
    monkeypatch.setenv("MEDIMG_NYU_DENSITY_REPO", str(repo))
    monkeypatch.delitem(sys.modules, "models_torch", raising=False)
    try:
        out = mg_qa.run_density(_study(tmp_path / "s"), output_dir=tmp_path / "o", model_type="histogram")
    finally:
        sys.modules.pop("models_torch", None)
        if str(repo) in sys.path:
            sys.path.remove(str(repo))
    assert out["birads_density"] == "a" and out["dense_breast"] is False
    assert fake_torch[0][0].endswith("BreastDensity_BaselineHistogramModel/model.p")
    assert fake_torch[0][1].get("weights_only") is True


def test_mg_density_missing_view_fails(tmp_path, fake_torch):
    study = _study(tmp_path / "s", views=("L-CC", "R-CC", "L-MLO"))
    with pytest.raises(mg_common.MgInputError):
        run_module("mg_density", study, model=FakeDensityModel())


# --- mg_mass_calc --------------------------------------------------------------


def test_saliency_regions_maps_back_with_flip():
    sal = np.zeros((2, 46, 30), dtype=np.float32)
    sal[1, 0:2, 0:3] = 0.8  # top-left of the (flipped) crop
    regs = saliency_regions(sal, (0, 0, 460, 300), (460, 600), flipped=True)
    assert len(regs) == 1 and regs[0]["saliency_class"] == "malignant"
    # crop x 0..30 in flipped image -> original x 570..600
    assert regs[0]["bbox"] == [0, 570, 20, 600]
    unflipped = saliency_regions(sal, (0, 0, 460, 300), (460, 600), flipped=False)
    assert unflipped[0]["bbox"] == [0, 0, 20, 30]


def test_mg_mass_calc_with_mocked_gmic(tmp_path, fake_torch):
    study = _study(tmp_path / "s", views=("L-CC", "R-MLO"))
    model = FakeGMIC()
    out = run_module("mg_mass_calc", study, output_dir=tmp_path / "out", model=model, order={"x": 1})
    assert model.calls == [(1, 1, 2944, 1920)] * 2
    assert set(out["per_view"]) == {"L-CC", "R-MLO"}
    assert out["max_malignant_prob"] == pytest.approx(0.7)
    assert len(out["findings"]) == 2
    assert {f["side"] for f in out["findings"]} == {"L", "R"}
    for f in out["findings"]:
        y0, x0, y1, x1 = f["bbox"]
        assert 0 <= y0 < y1 <= 64 and 0 <= x0 < x1 <= 48
    right = next(f for f in out["findings"] if f["side"] == "R")
    assert right["bbox"][1] >= 18  # mapped back onto the right-side breast block
    assert "does not distinguish" in out["finding_types_note"]


def test_mg_mass_calc_via_fake_gmic_repo(tmp_path, fake_torch):
    repo = tmp_path / "gmic"
    (repo / "src" / "modeling").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("")
    (repo / "src" / "modeling" / "__init__.py").write_text("")
    (repo / "src" / "modeling" / "gmic.py").write_text(
        "import sys\n"
        "class GMIC:\n"
        "    def __init__(self, params):\n"
        "        self.params = params\n"
        "        self.inner = sys.modules['_fake_gmic_inner']\n"
        "    def load_state_dict(self, s, strict=True): self.strict = strict\n"
        "    def to(self, d): return self\n"
        "    def eval(self): return self\n"
        "    def __call__(self, x):\n"
        "        out = self.inner(x); self.saliency_map = self.inner.saliency_map; return out\n"
    )
    saved_src = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "src" or k.startswith("src.")}
    sys.modules["_fake_gmic_inner"] = FakeGMIC(probs=(0.1, 0.2))
    try:
        out = mg_qa.run_mass_calc(_study(tmp_path / "s", views=("L-CC",)), repo_dir=str(repo), model_index="4",
                                  output_dir=tmp_path / "o")
    finally:
        for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
            del sys.modules[k]
        sys.modules.update(saved_src)
        sys.modules.pop("_fake_gmic_inner", None)
        if str(repo) in sys.path:
            sys.path.remove(str(repo))
    assert out["model_index"] == "4" and out["per_view"]["L-CC"]["malignant_prob"] == pytest.approx(0.2)
    assert fake_torch[0][0].endswith("models/sample_model_4.p")


# --- mg_prior_comparison ---------------------------------------------------------


def _f(view, bbox, cls="malignant", score=0.9):
    return {"type": "suspicious_region", "saliency_class": cls, "view": view, "bbox": bbox, "score": score}


def _result(findings, mal=0.2):
    pv = {v: {"image_shape": [100, 100], "malignant_prob": mal} for v in mg_common.VIEWS}
    return {"per_view": pv, "findings": findings}


def test_compare_findings_categories():
    cur = _result([
        _f("L-CC", [10, 10, 20, 20]),  # stable
        _f("R-CC", [50, 50, 70, 70]),  # grown (prior 10x10 -> 20x20)
        _f("L-MLO", [80, 80, 90, 90]),  # new
    ])
    pri = _result([
        _f("L-CC", [11, 11, 21, 21]),
        _f("R-CC", [55, 55, 65, 65]),
        _f("R-MLO", [30, 30, 40, 40]),  # resolved
        _f("L-CC", [10, 10, 20, 20], cls="benign"),  # different class: not matched
    ])
    m = mg_qa.compare_findings(cur, pri)
    assert {k: len(v) for k, v in m.items()} == {"new": 1, "stable": 1, "grown": 1, "reduced": 0, "resolved": 2}
    assert m["grown"][0]["area_ratio"] == pytest.approx(4.0)


def test_prior_comparison_from_json_and_order_sidecar(tmp_path):
    cur = tmp_path / "current.json"
    pri = tmp_path / "prior.json"
    cur.write_text(json.dumps({"mass_calc": _result([_f("L-CC", [80, 80, 90, 90])], mal=0.6),
                               "density": {"birads_density": "c"}}))
    pri.write_text(json.dumps({"mass_calc": _result([], mal=0.1), "density": {"birads_density": "b"}}))
    out = run_module("mg_prior_comparison", cur, order={"prior_path": "prior.json"}, output_dir=tmp_path / "o")
    assert out["counts"]["new"] == 1
    assert out["density"] == {"current": "c", "prior": "b", "change": "increased", "delta": 1}
    assert any("new malignant region on L-CC" in i for i in out["issues"])
    assert any("density increased" in i for i in out["issues"])
    assert sum("malignant probability rose" in i for i in out["issues"]) == 4
    assert (tmp_path / "o" / "mg_prior_comparison.json").exists()


def test_prior_comparison_requires_prior(tmp_path):
    with pytest.raises(ValueError, match="prior_path"):
        run_module("mg_prior_comparison", tmp_path)


def test_prior_comparison_runs_models_on_studies(tmp_path, fake_torch):
    cur = _study(tmp_path / "cur")
    pri = _study(tmp_path / "pri")
    out = mg_qa.run_prior_comparison(
        cur, prior_path=str(pri), model=FakeGMIC(), output_dir=tmp_path / "o", with_density=False
    )
    assert out["counts"]["stable"] == 4 and out["counts"]["new"] == 0 and out["issues"] == []
    assert out["density"] is None
