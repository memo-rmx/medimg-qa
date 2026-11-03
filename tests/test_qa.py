import sys
import types

import pytest

from medimg_kaggle.qa import report_qa


def test_report_laterality_mismatch():
    r = report_qa.run("Fractura del radio izquierdo.", order={"laterality": "derecho"})
    assert any("laterality mismatch" in i for i in r["issues"])


def test_report_both_sides():
    r = report_qa.run("Rodilla derecha normal. Rodilla izquierda con derrame.")
    assert any("both" in i for i in r["issues"])


def test_critical_without_notification_and_with():
    assert report_qa.run("Se observa neumotórax apical.")["issues"]
    assert not report_qa.run("Se observa neumotórax apical. Se comunicó al médico tratante.")["issues"]


def test_tep_word_boundary_no_false_positive():
    assert not report_qa.run("Septo nasal sin desviación.")["issues"]


def test_clinical_question_and_llm_hook_disabled():
    r = report_qa.run("Pulmones claros.", order={"clinical_question": "descartar neumonía"}, conclusion_text="Sin hallazgos.")
    assert r["issues"]
    with pytest.raises(NotImplementedError):
        report_qa.run("x", llm_hook=lambda *a: None)


def _dcm(path, **tags):
    pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    for k, v in tags.items():
        setattr(ds, k, v)
    ds.save_as(path)
    return path


def test_technical_qa_mismatches(tmp_path):
    from medimg_kaggle.qa import technical_qa

    f = _dcm(tmp_path / "a.dcm", Modality="CR", BodyPartExamined="HAND", Laterality="L", SeriesDescription="MANO PA")
    r = technical_qa.run(f, order={"modality": "CR", "body_part": "HAND", "laterality": "R", "series_keywords": ["OBLICUA"]})
    assert len(r["issues"]) == 2
    ok = technical_qa.run(tmp_path, order={"modality": "CR", "laterality": "L"})
    assert ok["issues"] == []


def test_rx_chest_with_mocked_xrv(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    from medimg_kaggle.adapters import torchxrayvision_adapter as mod

    class _NG:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    class T:
        def __init__(self, a): self.a = a
        def unsqueeze(self, i): return self
        def float(self): return self
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return self.a

    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = lambda: _NG()
    fake_torch.from_numpy = T
    xrv = types.ModuleType("torchxrayvision")
    xrv.datasets = types.SimpleNamespace(normalize=lambda img, m: img / m,
                                         XRayCenterCrop=lambda: (lambda x: x),
                                         XRayResizer=lambda n: (lambda x: x))

    from typing import ClassVar

    class Model:
        pathologies: ClassVar[list[str]] = ["Pneumothorax", "Effusion"]
        def __call__(self, x): return [T(np.array([0.9, 0.1]))]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchxrayvision", xrv)
    monkeypatch.setattr(mod, "_load_pixel_array", lambda p: np.full((224, 224), 4095, dtype="float32"))
    img = tmp_path / "cxr.dcm"
    img.write_bytes(b"x")
    res = mod.RxChestAdapter().run(img, tmp_path / "out", model=Model())
    assert res.metadata["pathologies"]["Pneumothorax"] == pytest.approx(0.9)
    assert res.output_path.exists()


def test_negations():
    assert not report_qa.run("Sin neumotórax.")["issues"]
    assert report_qa.run("Neumotórax derecho. No se comunicó al médico.")["issues"]
