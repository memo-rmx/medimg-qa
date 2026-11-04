"""Tests for the MG (mammography) modules.

Only synthetic DICOMs and mocked torch/upstream models are used: no real
patient data, no weight downloads, no network.
"""

from __future__ import annotations

import hashlib
import hmac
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
from medimg_kaggle.pseudonym import key_id, pseudonymize  # noqa: E402

from medimg_kaggle.qa import contract, export, mg_common, mg_qa  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _pseudonym_key(monkeypatch):
    monkeypatch.setenv("MEDIMG_PSEUDO_KEY", "unit-test-key")
    monkeypatch.delenv("MEDIMG_ALLOW_NON_COMMERCIAL", raising=False)
    monkeypatch.delenv("MEDIMG_ALLOW_GATED", raising=False)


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
    t.__version__ = "2.4.0"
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


def _mg_dcm(path: Path, lat: str, view: str, shape=(64, 48), value=1000, photometric="MONOCHROME2", modality="MG",
            patient="SYNTH-PAT-1", study="1.2.826.0.1.3680043.8.498.1", date="20250101", **extra):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = modality
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    if patient is not None:
        ds.PatientID = patient
    if study is not None:
        ds.StudyInstanceUID = study
    ds.StudyDate = date
    if lat is not None:
        ds.ImageLaterality = lat
    ds.ViewPosition = view
    for k, v in extra.items():
        setattr(ds, k, v)
    ds.Rows, ds.Columns = shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    arr = np.zeros(shape, dtype=np.uint16)
    # synthetic "breast": bright block on the chest-wall side
    if lat != "R":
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
    views = mg_common.load_study(study)
    assert set(views) == set(mg_common.VIEWS)
    assert views["L-CC"].pixels.max() == 1000
    assert views.identity() == {"patient_pseudo_id": pseudonymize("SYNTH-PAT-1", "pt"),
                                "study_pseudo_id": pseudonymize("1.2.826.0.1.3680043.8.498.1", "st")}
    assert views["L-CC"].image_id.startswith("file-")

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


def test_license_never_blocks_non_commercial(monkeypatch):
    for var in ("MEDIMG_ALLOW_NON_COMMERCIAL", "MEDIMG_ALLOW_GATED", "MEDIMG_ENABLE_MODELS"):
        monkeypatch.delenv(var, raising=False)
    assert mg_common.check_model_license("mg_density_model")["license_flags"] == ["none"]
    # non_commercial: registro informativo, sin opt-in.
    assert mg_common.check_model_license("mammo_clip")["id"] == "mammo_clip"
    assert mg_common.check_model_license("mammo_clip", allow_non_commercial=False)["id"] == "mammo_clip"
    from medimg_kaggle.qa import license_audit

    notes = license_audit.ensure_model_allowed("mammo_clip")["license_notices"]
    assert any(n.startswith("non_commercial") for n in notes)


def test_mg_catalog_follows_common_license_contract():
    import yaml

    hedge = ("unknown", "verify", "confirm", "unverified", "tentative")
    entries = yaml.safe_load((ROOT / "models" / "catalog" / "mg.yaml").read_text(encoding="utf-8"))["models"]
    assert {e["id"] for e in entries} == {"mg_density_model", "mg_mass_calc_model", "mammo_clip"}
    for e in entries:
        assert isinstance(e["license_source"], list) and e["license_source"], e["id"]
        assert all(u.startswith("https://") for u in e["license_source"]), e["id"]
        assert len(str(e["license_verified"])) == 10, e["id"]  # YYYY-MM-DD
        assert "license_sources" not in e
        if e["license_flags"] == ["none"]:
            assert not any(h in e["license_weights"].lower() for h in hedge), e["id"]
    try:
        from medimg_kaggle.qa import license_audit
    except ImportError:
        return  # common's audit not merged yet
    for e in entries:
        assert license_audit.classify(e)["verified"], e["id"]


def test_safe_torch_load_requires_weights_only():
    calls = []
    t = types.SimpleNamespace(__version__="2.1.0", load=lambda p, **kw: calls.append(kw) or {"ok": 1})
    assert mg_common.safe_torch_load(t, "w.p", "cpu") == {"ok": 1}
    assert calls[0]["weights_only"] is True
    old = types.SimpleNamespace(__version__="1.1.0", load=lambda *a, **kw: pytest.fail("must not unpickle"))
    with pytest.raises(RuntimeError, match="weights_only"):
        mg_common.safe_torch_load(old, "w.p", "cpu")

    def rejects(path, map_location=None, **kw):
        raise TypeError("load() got an unexpected keyword argument 'weights_only'")

    with pytest.raises(RuntimeError, match="refusing"):
        mg_common.safe_torch_load(types.SimpleNamespace(load=rejects), "w.p", "cpu")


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
    assert set(out["identity"]) == {"patient_pseudo_id", "study_pseudo_id"}
    assert out["identity"]["patient_pseudo_id"].startswith("pt-")
    assert out["identity"]["study_pseudo_id"].startswith("st-")
    assert out["pseudonymization"] == {"method": "hmac-sha256", "key": "env", "key_id": key_id()}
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


# --- strict study validation -----------------------------------------------------


@pytest.mark.parametrize("field,kw,msg", [
    ("patient", {"patient": "SYNTH-PAT-2"}, "mixes 2 patients"),
    ("study", {"study": "1.2.826.0.1.3680043.8.498.2"}, "mixes 2 studies"),
    ("modality", {"modality": "CT"}, "only Modality=MG"),
    ("no_patient", {"patient": None}, "non-empty PatientID"),
    ("no_study", {"study": None}, "StudyInstanceUID"),
])
def test_load_study_rejects_mixed_or_unverifiable_folders(tmp_path, field, kw, msg):
    study = _study(tmp_path / "s", views=("L-CC", "R-CC", "L-MLO"))
    _mg_dcm(study / "R-MLO.dcm", "R", "MLO", **kw)
    with pytest.raises(mg_common.MgInputError, match=msg):
        mg_common.load_study(study)


@pytest.mark.parametrize("lat,pos,extra,msg", [
    ("L", "ML", {}, "non-standard ViewPosition 'ML'"),
    ("L", "LM", {}, "non-standard ViewPosition 'LM'"),
    ("L", "XCCL", {}, "non-standard ViewPosition 'XCCL'"),
    ("B", "CC", {}, "laterality"),
    ("L", "CC", {"Laterality": "R"}, "laterality"),  # ImageLaterality vs Laterality conflict
    (None, "CC", {}, "laterality"),
])
def test_load_study_rejects_ambiguous_views(tmp_path, lat, pos, extra, msg):
    study = _study(tmp_path / "s")
    _mg_dcm(study / "extra.dcm", lat, pos, **extra)
    with pytest.raises(mg_common.MgInputError, match=msg):
        mg_common.load_study(study)


def test_ambiguous_views_need_explicit_selection(tmp_path):
    study = _study(tmp_path / "s", views=("L-CC", "R-CC", "R-MLO"))
    (study / "sub").mkdir()
    ml = _mg_dcm(study / "sub" / "lateral.dcm", "L", "ML")
    _mg_dcm(study / "dup.dcm", "R", "CC")  # duplicate R-CC
    with pytest.raises(mg_common.MgInputError, match="view R-CC appears 2 times"):
        mg_common.load_study(study)
    with pytest.raises(mg_common.MgInputError, match="missing required view"):
        mg_common.load_study(study, view_overrides={"dup.dcm": None}, ignore_nonstandard=True)
    sop = str(pydicom.dcmread(ml).SOPInstanceUID)
    by_path = mg_common.load_study(study, view_overrides={"dup.dcm": None, "sub/lateral.dcm": "L-MLO"})
    by_uid = mg_common.load_study(study, view_overrides={"dup.dcm": None, sop: "L-MLO"})
    assert set(by_path) == set(by_uid) == set(mg_common.VIEWS)
    assert by_path.excluded == 1
    with pytest.raises(mg_common.MgInputError, match="view_overrides values"):
        mg_common.load_study(study, view_overrides={"dup.dcm": "L-ML"})
    rows = mg_common.describe_study(study)
    assert {r["path"] for r in rows} >= {"dup.dcm", "sub/lateral.dcm"}


def test_ignore_nonstandard_is_explicit_opt_in(tmp_path):
    study = _study(tmp_path / "s")
    _mg_dcm(study / "spot.dcm", "L", "XCCL")
    loaded = mg_common.load_study(study, ignore_nonstandard=True)
    assert set(loaded) == set(mg_common.VIEWS) and loaded.excluded == 1


# --- no original identifiers in outputs ---------------------------------------------


def test_outputs_carry_only_pseudonyms(tmp_path, fake_torch):
    study = _study(tmp_path / "JUAN_PEREZ_1970", patient="PAT-SECRET-123")
    out_dir = tmp_path / "out"
    mc = run_module("mg_mass_calc", study, output_dir=out_dir / "mc", model=FakeGMIC())
    de = run_module("mg_density", study, output_dir=out_dir / "de", model=FakeDensityModel())
    for res in (mc, de):
        text = Path(res["output_path"]).read_text()
        for secret in ("JUAN_PEREZ", "PAT-SECRET", "1.2.826.0.1.3680043", str(tmp_path), ".dcm"):
            assert secret not in text
        assert set(res["identity"]) == {"patient_pseudo_id", "study_pseudo_id"}  # exactly these keys
        assert res["identity"]["patient_pseudo_id"] == pseudonymize("PAT-SECRET-123", "pt")
        assert not any(k in res for k in ("patient_pid", "study_pid", "pseudonym_key_id"))
    assert mc["identity"] == de["identity"]


def test_pseudonyms_depend_on_key(monkeypatch):
    a = pseudonymize("PAT-1", "pt")
    monkeypatch.setenv("MEDIMG_PSEUDO_KEY", "other")
    assert pseudonymize("PAT-1", "pt") != a
    monkeypatch.delenv("MEDIMG_PSEUDO_KEY")
    from medimg_kaggle import pseudonym

    assert pseudonym.is_ephemeral() and pseudonym.key_mode() == "ephemeral"
    assert pseudonymize("PAT-1", "pt") == pseudonymize("PAT-1", "pt")
    assert pseudonymize(None, "pt") is None and pseudonymize("  ", "st") is None


def _common_formula(key: str, value, prefix: str) -> str:
    """Common-contract formula (qa/contract.py on claude/common), reimplemented here."""
    digest = hmac.new(key.encode("utf-8"), f"{prefix}:{str(value).strip()}".encode("utf-8"),
                      hashlib.sha256).hexdigest()[:16]
    return f"{prefix}-{digest}"


@pytest.mark.parametrize("value,prefix", [
    ("SYNTH-PAT-1", "pt"), ("1.2.826.0.1.3680043.8.498.1", "st"),
    ("1.2.826.0.1.3680043.8.498.2", "se"), ("caso/L_CC.dcm", "file"), ("  SYNTH-PAT-1 ", "pt"),
])
def test_pseudonymize_matches_common_formula(monkeypatch, value, prefix):
    monkeypatch.setenv("MEDIMG_PSEUDO_KEY", "clave-sintetica-compartida")
    monkeypatch.delenv("MEDIMG_PSEUDONYM_KEY", raising=False)
    from medimg_kaggle import pseudonym

    assert pseudonym.ENV_KEY == "MEDIMG_PSEUDO_KEY" and pseudonym.key_mode() == "env"
    assert pseudonymize(value, prefix) == _common_formula("clave-sintetica-compartida", value, prefix)
    assert pseudonym.PREFIXES == {"patient": "pt", "study": "st", "series": "se", "file": "file"}


def test_old_key_variable_is_ignored(monkeypatch):
    monkeypatch.delenv("MEDIMG_PSEUDO_KEY")
    monkeypatch.setenv("MEDIMG_PSEUDONYM_KEY", "clave-antigua")
    from medimg_kaggle import pseudonym

    assert pseudonym.key_mode() == "ephemeral"
    assert pseudonymize("X", "pt") != _common_formula("clave-antigua", "X", "pt")


def test_kaggle_manifest_has_no_original_paths(tmp_path, monkeypatch):
    import importlib.util

    ds = tmp_path / "input" / "ds"
    _study(ds / "JUAN_PEREZ" / "estudio_2024", patient="PAT-SECRET")
    bad_case = _study(ds / "MARIA_LOPEZ" / "estudio_2023", views=("L-CC",), patient="PAT-OTHER")
    import medimg_kaggle.modules as modules

    def fake_run_module(module_id, input_path, **kw):
        if Path(input_path) == bad_case:
            raise ValueError(f"cannot read {input_path}")
        return {"echo": str(input_path), "nested": {"rel": "JUAN_PEREZ/estudio_2024"}}

    monkeypatch.setattr(modules, "run_module", fake_run_module)
    monkeypatch.setenv("MEDIMG_MODULE_ID", "mg_mass_calc")
    monkeypatch.setenv("MEDIMG_DATASET", "ds")
    monkeypatch.setenv("MEDIMG_SKIP_PIP", "1")
    spec = importlib.util.spec_from_file_location("runner_mg", ROOT / "kaggle" / "runner_template.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.KAGGLE_INPUT_ROOT = tmp_path / "input"
    r.KAGGLE_OUTPUT_ROOT = tmp_path / "out"
    assert r.main() == 3  # one ok, one error
    text = (tmp_path / "out" / "manifest.json").read_text()
    for secret in ("JUAN_PEREZ", "MARIA_LOPEZ", "estudio_", str(tmp_path)):
        assert secret not in text
    man = json.loads(text)
    assert man["pseudonymization"] == {"method": "hmac-sha256", "key": "env", "key_id": key_id()}
    assert "pseudonym_key_ephemeral" not in man and "pseudonym_key_id" not in man
    assert {run["input"] for run in man["runs"]} == {
        contract.case_pseudo_id("JUAN_PEREZ/estudio_2024"), contract.case_pseudo_id("MARIA_LOPEZ/estudio_2023")}
    assert all(run["input"].startswith("file-") for run in man["runs"])
    err = next(run for run in man["runs"] if run["status"] == "error")
    assert err["error_type"] == "ValueError" and err["error"].startswith("ValueError: cannot read <")
    assert "traceback" not in err and "Traceback" not in text


# --- mg_prior_comparison ---------------------------------------------------------

PAT = "SYNTH-PAT-1"


def _ident(patient=PAT, study="S-current"):
    return {"identity": {"patient_pseudo_id": pseudonymize(patient, "pt"), "study_pseudo_id": pseudonymize(study, "st")},
            "pseudonymization": {"key": "env", "key_id": key_id()}}


def _f(view, bbox, cls="malignant", score=0.9):
    return {"type": "suspicious_region", "saliency_class": cls, "view": view, "bbox": bbox, "score": score}


def _result(findings, mal=0.2, **ident):
    pv = {v: {"image_shape": [100, 100], "malignant_prob": mal} for v in mg_common.VIEWS}
    return {**_ident(**ident), "per_view": pv, "findings": findings}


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
    ], study="S-prior")
    m = mg_qa.compare_findings(cur, pri)
    assert {k: len(v) for k, v in m.items()} == {"new": 1, "stable": 1, "grown": 1, "reduced": 0, "resolved": 2}
    assert m["grown"][0]["area_ratio"] == pytest.approx(4.0)


def _write(path, mass_calc, density=None):
    path.write_text(json.dumps({"mass_calc": mass_calc, "density": density}))
    return path


def test_prior_comparison_from_json_and_order_sidecar(tmp_path):
    cur = _write(tmp_path / "current.json", _result([_f("L-CC", [80, 80, 90, 90])], mal=0.6),
                 {**_ident(), "birads_density": "c"})
    _write(tmp_path / "prior.json", _result([], mal=0.1, study="S-prior"),
           {**_ident(study="S-prior"), "birads_density": "b"})
    out = run_module("mg_prior_comparison", cur, order={"prior_path": "prior.json"}, output_dir=tmp_path / "o")
    assert out["counts"]["new"] == 1
    assert out["density"] == {"current": "c", "prior": "b", "change": "increased", "delta": 1}
    assert any("new malignant region on L-CC" in i for i in out["issues"])
    assert any("density increased" in i for i in out["issues"])
    assert sum("malignant probability rose" in i for i in out["issues"]) == 4
    saved = (tmp_path / "o" / "mg_prior_comparison.json").read_text()
    assert "prior.json" not in saved and str(tmp_path) not in saved
    assert out["identity"] == {"status": "verified",
                               "patient_pseudo_id": _ident()["identity"]["patient_pseudo_id"],
                               "current_study_pseudo_id": _ident()["identity"]["study_pseudo_id"],
                               "prior_study_pseudo_id": _ident(study="S-prior")["identity"]["study_pseudo_id"]}
    assert out["pseudonymization"] == _ident()["pseudonymization"]


@pytest.mark.parametrize("prior_kw,msg", [
    ({"patient": "OTHER-PATIENT", "study": "S-prior"}, "different patient"),
    ({"study": "S-current"}, "same study"),
])
def test_prior_comparison_rejects_other_patient_or_same_study(tmp_path, prior_kw, msg):
    cur = _write(tmp_path / "c.json", _result([]))
    pri = _write(tmp_path / "p.json", _result([], **prior_kw))
    with pytest.raises(mg_common.PatientMismatchError, match=msg):
        run_module("mg_prior_comparison", cur, prior_path=str(pri))


def test_prior_comparison_rejects_unverifiable_identity(tmp_path):
    cur = _write(tmp_path / "c.json", _result([]))
    no_id = _result([], study="S-prior")
    del no_id["identity"]["patient_pseudo_id"]
    pri = _write(tmp_path / "p.json", no_id)
    with pytest.raises(mg_common.PatientMismatchError, match="cannot verify"):
        run_module("mg_prior_comparison", cur, prior_path=str(pri))
    other_key = {**_result([], study="S-prior"), "pseudonymization": {"key": "env", "key_id": "deadbeef0000"}}
    _write(pri, other_key)
    with pytest.raises(mg_common.PatientMismatchError, match="different keys"):
        run_module("mg_prior_comparison", cur, prior_path=str(pri))
    mixed = _write(tmp_path / "m.json", _result([], study="S-prior"), {**_ident(study="S-x"), "birads_density": "a"})
    with pytest.raises(mg_common.PatientMismatchError, match="different studies"):
        run_module("mg_prior_comparison", cur, prior_path=str(mixed))


def test_prior_comparison_requires_prior(tmp_path):
    with pytest.raises(ValueError, match="prior_path"):
        run_module("mg_prior_comparison", tmp_path)


def test_prior_comparison_runs_models_on_studies(tmp_path, fake_torch):
    cur = _study(tmp_path / "cur", study="1.2.3.2", date="20250101")
    pri = _study(tmp_path / "pri", study="1.2.3.1", date="20240101")
    out = mg_qa.run_prior_comparison(
        cur, prior_path=str(pri), model=FakeGMIC(), output_dir=tmp_path / "o", with_density=False
    )
    assert out["counts"]["stable"] == 4 and out["counts"]["new"] == 0 and out["issues"] == []
    assert out["density"] is None

    other = _study(tmp_path / "other", patient="SYNTH-PAT-9", study="1.2.3.9", date="20240101")
    with pytest.raises(mg_common.PatientMismatchError, match="different patient"):
        mg_qa.run_prior_comparison(cur, prior_path=str(other), model=FakeGMIC(), with_density=False)
    newer = _study(tmp_path / "newer", study="1.2.3.3", date="20260101")
    with pytest.raises(ValueError, match="not older"):
        mg_qa.run_prior_comparison(cur, prior_path=str(newer), model=FakeGMIC(), with_density=False)


def _with_identity(ident):
    res = _result([])
    res["identity"] = ident
    return res


@pytest.mark.parametrize("side,ident,msg", [
    ("prior", {"study_pseudo_id": "st-prior"}, r"missing prior\.patient_pseudo_id"),
    ("prior", {"patient_pseudo_id": None, "study_pseudo_id": "st-prior"}, r"missing prior\.patient_pseudo_id"),
    ("prior", {"patient_pseudo_id": "PLACEHOLDER"}, r"missing prior\.study_pseudo_id"),
    ("current", {"patient_pseudo_id": "PLACEHOLDER", "study_pseudo_id": ""}, r"missing current\.study_pseudo_id"),
    ("current", {"study_pseudo_id": "st-x"}, r"missing current\.patient_pseudo_id"),
    ("prior", {"patient_pseudo_id": "PLACEHOLDER", "study_pseudo_id": "1.2.840.113619.2.55.3"}, "raw DICOM UID"),
    ("current", {"patient_pseudo_id": "1.2.840.10008.1", "study_pseudo_id": "st-x"}, "raw DICOM UID"),
    ("prior", "no-es-un-objeto", "no identity block"),
])
def test_prior_comparison_rejects_incomplete_or_raw_identity(tmp_path, side, ident, msg):
    pt = _ident()["identity"]["patient_pseudo_id"]
    if isinstance(ident, dict):
        ident = {k: (pt if v == "PLACEHOLDER" else v) for k, v in ident.items()}
    good = {"current": _result([]), "prior": _result([], study="S-prior")}
    good[side] = _with_identity(ident)
    cur = _write(tmp_path / "c.json", good["current"])
    pri = _write(tmp_path / "p.json", good["prior"])
    with pytest.raises(mg_common.PatientMismatchError, match=msg):
        run_module("mg_prior_comparison", cur, prior_path=str(pri))


def test_check_same_patient_contract():
    cur = _ident()["identity"]
    pri = _ident(study="S-prior")["identity"]
    out = mg_qa.check_same_patient({"identity": cur}, {"identity": pri})
    assert out["status"] == "verified" and out["prior_study_pseudo_id"] == pri["study_pseudo_id"]
    with pytest.raises(mg_common.PatientMismatchError, match="different patient"):
        mg_qa.check_same_patient({"identity": cur}, {"identity": _ident("OTRO", "S-prior")["identity"]})
    with pytest.raises(mg_common.PatientMismatchError, match="same study"):
        mg_qa.check_same_patient({"identity": cur}, {"identity": dict(cur)})
    with pytest.raises(mg_common.PatientMismatchError, match="missing"):
        mg_qa.check_same_patient({"identity": cur}, {"identity": {"patient_pseudo_id": cur["patient_pseudo_id"]}})


# --- common contract: allowlist export + sanitized errors --------------------------


def _export(module_or_model, value, out_dir, study, ds, *, model=False):
    schema = export.schema_for(model_id=module_or_model) if model else export.schema_for(module_id=module_or_model)
    hide = contract.input_replacements(study, ds, stems=False)
    return export.export_structured(json.loads(json.dumps(value, default=str)), schema,
                                    output_dir=out_dir, replacements=hide)


def test_mg_outputs_pass_allowlist_with_zero_redactions(tmp_path, fake_torch):
    ds = tmp_path / "ds"
    study = _study(ds / "JUAN_PEREZ_1970" / "estudio_2024", patient="PAT-SECRET-123")
    de_dir, mc_dir = tmp_path / "out" / "de", tmp_path / "out" / "mc"
    de = run_module("mg_density", study, output_dir=de_dir, model=FakeDensityModel())
    mc = run_module("mg_mass_calc", study, output_dir=mc_dir, model=FakeGMIC())
    assert mc["findings"], "the fake GMIC must produce at least one region"
    for module_id, res, out_dir in (("mg_density", de, de_dir), ("mg_mass_calc", mc, mc_dir)):
        clean, redacted = _export(module_id, res, out_dir, study, ds)
        assert redacted == 0, (module_id, clean)
        assert clean["identity"] == res["identity"] and clean["output_path"] == Path(res["output_path"]).name
    for model_id, res, out_dir in (("mg_density_model", de, de_dir), ("mg_mass_calc_model", mc, mc_dir)):
        meta = {k: v for k, v in res.items() if k != "output_path"}
        assert _export(model_id, meta, out_dir, study, ds, model=True)[1] == 0

    cur = _write(tmp_path / "current.json", _result([_f("L-CC", [80, 80, 90, 90])], mal=0.6),
                 {**_ident(), "birads_density": "c"})
    _write(tmp_path / "prior.json", _result([_f("R-CC", [10, 10, 20, 20])], mal=0.1, study="S-prior"),
           {**_ident(study="S-prior"), "birads_density": "b"})
    pc_dir = tmp_path / "out" / "pc"
    pc = run_module("mg_prior_comparison", cur, prior_path=str(tmp_path / "prior.json"), output_dir=pc_dir)
    clean, redacted = _export("mg_prior_comparison", pc, pc_dir, cur, tmp_path)
    assert redacted == 0, clean
    assert clean["identity"]["status"] == "verified"


def test_mg_allowlist_redacts_injected_path_and_uid(tmp_path, fake_torch):
    ds = tmp_path / "ds"
    study = _study(ds / "caso", patient="PAT-1")
    out_dir = tmp_path / "out"
    mc = run_module("mg_mass_calc", study, output_dir=out_dir, model=FakeGMIC())
    mc["identity"]["study_pseudo_id"] = "1.2.840.113619.2.55.3.604688119"
    mc["per_view"]["L-CC"]["image_id"] = str(study / "L_CC.dcm")
    mc["output_path"] = str(study / "fuera.json")
    mc["extra_field"] = "no declarado"
    clean, redacted = _export("mg_mass_calc", mc, out_dir, study, ds)
    assert redacted == 4
    text = json.dumps(clean)
    assert "1.2.840.113619" not in text and str(study) not in text and "extra_field" not in text
    assert clean["identity"]["study_pseudo_id"] == export.REDACTED


def test_runner_error_is_sanitized_without_traceback(tmp_path, monkeypatch):
    import importlib.util

    ds = tmp_path / "input" / "ds"
    case = _study(ds / "MARIA_LOPEZ_1980" / "estudio_2023", views=("L-CC",), patient="PAT-OTHER")
    uid = "1.2.840.113619.2.55.3.604688119.971.1700000000.123"
    import medimg_kaggle.modules as modules

    def fake_run_module(module_id, input_path, **kw):
        raise mg_common.MgInputError(
            f"cannot read {input_path} (folder MARIA_LOPEZ_1980, stem estudio_2023, file L_CC, uid {uid})")

    monkeypatch.setattr(modules, "run_module", fake_run_module)
    monkeypatch.setenv("MEDIMG_MODULE_ID", "mg_density")
    monkeypatch.setenv("MEDIMG_DATASET", "ds")
    monkeypatch.setenv("MEDIMG_SKIP_PIP", "1")
    spec = importlib.util.spec_from_file_location("runner_mg_err", ROOT / "kaggle" / "runner_template.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.KAGGLE_INPUT_ROOT = tmp_path / "input"
    r.KAGGLE_OUTPUT_ROOT = tmp_path / "out"
    assert r.main() == 2  # nothing processed
    text = (tmp_path / "out" / "manifest.json").read_text()
    for secret in (str(case), str(tmp_path), "MARIA_LOPEZ_1980", "estudio_2023", uid, "1.2.840.113619", "Traceback"):
        assert secret not in text, secret
    [run] = json.loads(text)["runs"]
    assert run["status"] == "error" and run["error_type"] == "MgInputError" and "traceback" not in run
    assert run["error"] == contract.error_fields(
        mg_common.MgInputError(f"cannot read {case} (folder MARIA_LOPEZ_1980, stem estudio_2023, file L_CC, uid {uid})"),
        contract.input_replacements(case, ds))["error"]


def test_mg_identity_errors_are_contract_errors():
    cur = _ident()["identity"]
    with pytest.raises(contract.IdentityError):
        mg_qa.check_same_patient({"identity": cur}, {"identity": _ident("OTRO", "S-prior")["identity"]})
    assert issubclass(mg_common.PatientMismatchError, contract.IdentityError)
    assert mg_qa.check_same_patient({"identity": cur}, {"identity": _ident(study="S-prior")["identity"]}) == \
        contract.check_same_subject({"identity": cur}, {"identity": _ident(study="S-prior")["identity"]})


def test_pseudonym_layer_delegates_to_contract(monkeypatch):
    from medimg_kaggle import pseudonym

    assert pseudonym.pseudonymize is contract.pseudonymize and pseudonym.ENV_KEY == contract.PSEUDO_KEY_ENV
    monkeypatch.delenv("MEDIMG_PSEUDO_KEY")
    assert pseudonym.key_mode() == contract.pseudo_key_mode() == "ephemeral"
    assert pseudonym.pseudonymize("X", "pt") == contract.pseudonymize("X", "pt")  # same ephemeral key
