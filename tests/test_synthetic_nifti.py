from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

nib = pytest.importorskip("nibabel")
np = pytest.importorskip("numpy")

from medimg_kaggle.adapters import TotalSegmentatorAdapter


@pytest.fixture
def synthetic_ct_nifti(tmp_path):
    volume = np.zeros((8, 8, 8), dtype=np.int16)
    volume[2:6, 2:6, 2:6] = 500  # a fake "soft tissue" blob
    affine = np.eye(4)
    img = nib.Nifti1Image(volume, affine)
    path = tmp_path / "synthetic_ct.nii.gz"
    nib.save(img, str(path))
    return path


def test_totalsegmentator_adapter_runs_on_synthetic_nifti(tmp_path, synthetic_ct_nifti):
    mock_fn = MagicMock()
    fake_api = types.ModuleType("totalsegmentator.python_api")
    fake_api.totalsegmentator = mock_fn
    fake_pkg = types.ModuleType("totalsegmentator")
    fake_pkg.python_api = fake_api
    sys.modules["totalsegmentator"] = fake_pkg
    sys.modules["totalsegmentator.python_api"] = fake_api
    try:
        output_dir = tmp_path / "out"
        adapter = TotalSegmentatorAdapter()
        result = adapter.run(synthetic_ct_nifti, output_dir, fast=True)

        assert result.metadata["input_kind"] == "nifti"
        loaded = nib.load(str(synthetic_ct_nifti))
        assert loaded.shape == (8, 8, 8)
        mock_fn.assert_called_once()
    finally:
        del sys.modules["totalsegmentator"]
        del sys.modules["totalsegmentator.python_api"]
