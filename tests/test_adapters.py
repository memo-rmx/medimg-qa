from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from medimg_kaggle.adapters import StubAdapter, TotalSegmentatorAdapter, get_adapter
from medimg_kaggle.adapters.base import RunResult
from medimg_kaggle.catalog import CatalogError


def test_get_adapter_returns_real_adapter_for_totalsegmentator():
    adapter = get_adapter("totalsegmentator")
    assert isinstance(adapter, TotalSegmentatorAdapter)


def test_get_adapter_returns_stub_for_everything_else():
    adapter = get_adapter("medsam2")
    assert isinstance(adapter, StubAdapter)


def test_get_adapter_unknown_id_raises():
    with pytest.raises(CatalogError):
        get_adapter("nope-not-a-model")


def test_stub_adapter_raises_not_implemented_with_hint(tmp_path):
    adapter = StubAdapter("medsam2")
    with pytest.raises(NotImplementedError) as excinfo:
        adapter.run(tmp_path / "in.nii.gz", tmp_path / "out")
    message = str(excinfo.value)
    assert "medsam2" in message
    assert "bowang-lab/MedSAM2" in message


def _install_fake_totalsegmentator_module(mock_fn: MagicMock) -> None:
    fake_api = types.ModuleType("totalsegmentator.python_api")
    fake_api.totalsegmentator = mock_fn
    fake_pkg = types.ModuleType("totalsegmentator")
    fake_pkg.python_api = fake_api
    sys.modules["totalsegmentator"] = fake_pkg
    sys.modules["totalsegmentator.python_api"] = fake_api


@pytest.fixture
def fake_totalsegmentator():
    mock_fn = MagicMock()
    _install_fake_totalsegmentator_module(mock_fn)
    yield mock_fn
    del sys.modules["totalsegmentator"]
    del sys.modules["totalsegmentator.python_api"]


def test_totalsegmentator_adapter_calls_upstream_api(tmp_path, fake_totalsegmentator):
    input_path = tmp_path / "ct.nii.gz"
    input_path.write_bytes(b"not a real nifti, just needs to exist")
    output_dir = tmp_path / "out"

    adapter = TotalSegmentatorAdapter()
    result = adapter.run(input_path, output_dir, task="total", fast=True, device="cpu")

    assert isinstance(result, RunResult)
    fake_totalsegmentator.assert_called_once()
    _, kwargs = fake_totalsegmentator.call_args
    assert kwargs["input"] == str(input_path)
    assert kwargs["output"] == str(output_dir)
    assert kwargs["task"] == "total"
    assert kwargs["fast"] is True
    assert kwargs["device"] == "cpu"
    assert result.metadata["input_kind"] == "nifti"
    assert output_dir.exists()


def test_totalsegmentator_adapter_detects_dicom_dir_input(tmp_path, fake_totalsegmentator):
    dicom_dir = tmp_path / "dicom_series"
    dicom_dir.mkdir()
    (dicom_dir / "slice001.dcm").write_bytes(b"fake dicom")
    output_dir = tmp_path / "out"

    adapter = TotalSegmentatorAdapter()
    result = adapter.run(dicom_dir, output_dir)

    assert result.metadata["input_kind"] == "dicom_dir"
    _, kwargs = fake_totalsegmentator.call_args
    assert kwargs["input"] == str(dicom_dir)


def test_totalsegmentator_adapter_missing_input_raises(tmp_path, fake_totalsegmentator):
    adapter = TotalSegmentatorAdapter()
    with pytest.raises(FileNotFoundError):
        adapter.run(tmp_path / "does_not_exist.nii.gz", tmp_path / "out")


def test_totalsegmentator_adapter_without_upstream_installed_raises_clear_error(tmp_path):
    # No fake module installed here: import should fail with a helpful message.
    sys.modules.pop("totalsegmentator", None)
    sys.modules.pop("totalsegmentator.python_api", None)
    adapter = TotalSegmentatorAdapter()
    with pytest.raises(RuntimeError) as excinfo:
        adapter.run(tmp_path / "ct.nii.gz", tmp_path / "out")
    assert "pip install TotalSegmentator" in str(excinfo.value)
