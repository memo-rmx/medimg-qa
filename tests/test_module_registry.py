"""Registro de módulos robusto a merges entre ramas de modalidad (sin datos, sin red)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from medimg_kaggle import modules
from medimg_kaggle.modules import ModuleError, get_module, registered_implementations
from medimg_kaggle.qa._lazy import LazyImpl

ROOT = Path(__file__).resolve().parents[1]
MODALITY_IDS = re.compile(r'"(?:tc|rx|rm|mg|eco)_[a-z_]*[a-z]"')
BASE_IDS = {'"tc_organ_volumes"', '"rx_chest"'}


def test_modules_py_has_no_modality_registrations():
    """Los módulos de modalidad viven en qa/registry_<modalidad>.py, nunca en modules.py."""
    src = (ROOT / "src/medimg_kaggle/modules.py").read_text(encoding="utf-8")
    assert set(MODALITY_IDS.findall(src)) <= BASE_IDS
    assert "return _run\n" not in src  # sin fábricas con cierre que git pueda fusionar mal


def test_every_registered_module_is_declared_and_callable():
    for module_id in registered_implementations():
        get_module(module_id)  # lanza ModuleError si no está en models/modules.yaml
        assert callable(modules._IMPLEMENTATIONS[module_id])
    for path in sorted((ROOT / "src/medimg_kaggle/qa").glob("registry_*.py")):
        mod = __import__(f"medimg_kaggle.qa.{path.stem}", fromlist=["IMPLEMENTATIONS"])
        assert mod.IMPLEMENTATIONS and set(mod.IMPLEMENTATIONS) <= set(registered_implementations())


def test_lazy_impl_imports_on_call_only(monkeypatch):
    impl = LazyImpl("json", "dumps")
    assert impl({"a": 1}) == '{"a": 1}' and "json" in repr(impl)


def _fake_registry(tmp_path, monkeypatch, name, body):
    from medimg_kaggle import qa

    pkg = tmp_path / "extra"
    pkg.mkdir(exist_ok=True)
    (pkg / f"{name}.py").write_text(body, encoding="utf-8")
    monkeypatch.setattr(qa, "__path__", [*qa.__path__, str(pkg)])


def test_discovery_picks_new_registry_and_rejects_duplicates(tmp_path, monkeypatch):
    _fake_registry(tmp_path, monkeypatch, "registry_zz_fake",
                   "IMPLEMENTATIONS = {'zz_fake_module': lambda p, **o: {'ok': True}}\n")
    found = modules._modality_implementations()
    assert found["zz_fake_module"]("x") == {"ok": True}

    _fake_registry(tmp_path, monkeypatch, "registry_zz_dup",
                   "IMPLEMENTATIONS = {'rx_chest': lambda p, **o: {}}\n")
    with pytest.raises(ModuleError, match="registered twice"):
        modules._modality_implementations()


def test_discovery_rejects_malformed_registry(tmp_path, monkeypatch):
    _fake_registry(tmp_path, monkeypatch, "registry_zz_bad", "IMPLEMENTATIONS = ['no-dict']\n")
    with pytest.raises(ModuleError, match="IMPLEMENTATIONS dict"):
        modules._modality_implementations()
