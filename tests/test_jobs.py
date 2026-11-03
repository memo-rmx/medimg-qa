from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from medimg_kaggle.catalog import CatalogError
from medimg_kaggle.jobs import JobError, generate_job, job_status, push_job


def test_generate_job_creates_expected_files(tmp_path):
    out_dir = tmp_path / "jobs" / "ts-smoke"
    result = generate_job("totalsegmentator", "someuser/ct-smoke-dataset", out_dir)

    assert result == out_dir
    assert (out_dir / "runner.py").exists()
    assert (out_dir / "kernel-metadata.json").exists()
    assert (out_dir / "medimg_kaggle").is_dir()
    assert (out_dir / "catalog").is_dir() and (out_dir / "modules.yaml").exists()
    assert (out_dir / "job.json").exists()

    runner_text = (out_dir / "runner.py").read_text()
    assert "'totalsegmentator'" in runner_text
    assert "'ct-smoke-dataset'" in runner_text

    metadata = json.loads((out_dir / "kernel-metadata.json").read_text())
    assert metadata["enable_gpu"] is True
    assert metadata["enable_internet"] is True
    assert metadata["dataset_sources"] == ["someuser/ct-smoke-dataset"]
    assert metadata["code_file"] == "runner.py"

    job_json = json.loads((out_dir / "job.json").read_text())
    assert job_json["model_id"] == "totalsegmentator"
    assert job_json["dataset"] == "someuser/ct-smoke-dataset"


def test_generate_job_unknown_model_raises(tmp_path):
    with pytest.raises(CatalogError):
        generate_job("not-a-real-model", "user/ds", tmp_path / "jobs" / "x")


def test_push_job_dry_run_never_calls_subprocess(tmp_path):
    out_dir = generate_job("totalsegmentator", "user/ds", tmp_path / "jobs" / "ts")
    with patch("medimg_kaggle.jobs.subprocess.run") as mock_run:
        result = push_job(out_dir, dry_run=True)
    mock_run.assert_not_called()
    assert result["dry_run"] is True
    assert result["command"] == ["kaggle", "kernels", "push", "-p", str(out_dir)]


def test_push_job_missing_job_dir_raises(tmp_path):
    with pytest.raises(JobError):
        push_job(tmp_path / "does-not-exist", dry_run=True)


def test_push_job_execute_calls_subprocess(tmp_path):
    out_dir = generate_job("totalsegmentator", "user/ds", tmp_path / "jobs" / "ts2")
    fake_result = type("P", (), {"returncode": 0, "stdout": "Kernel pushed", "stderr": ""})()
    with patch("medimg_kaggle.jobs.subprocess.run", return_value=fake_result) as mock_run:
        result = push_job(out_dir, dry_run=False)
    mock_run.assert_called_once()
    assert result["dry_run"] is False
    assert "Kernel pushed" in result["stdout"]


def test_job_status_dry_run():
    result = job_status("user/some-kernel", dry_run=True)
    assert result == {"dry_run": True, "command": ["kaggle", "kernels", "status", "user/some-kernel"]}


def test_job_status_calls_subprocess():
    fake_result = type("P", (), {"returncode": 0, "stdout": "complete", "stderr": ""})()
    with patch("medimg_kaggle.jobs.subprocess.run", return_value=fake_result) as mock_run:
        result = job_status("user/some-kernel")
    mock_run.assert_called_once()
    assert result["stdout"] == "complete"
