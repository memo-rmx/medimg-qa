from __future__ import annotations

import json

from medimg_kaggle.cli import main


def test_list_models_cli(capsys):
    rc = main(["list-models"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "totalsegmentator" in out
    assert "medsam2" in out


def test_generate_job_cli(tmp_path, capsys):
    out_dir = tmp_path / "jobs" / "cli-job"
    rc = main(
        [
            "generate-job",
            "--model",
            "totalsegmentator",
            "--dataset",
            "user/ds",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "kernel-metadata.json").exists()


def test_push_job_cli_dry_run_by_default(tmp_path, capsys):
    out_dir = tmp_path / "jobs" / "cli-job2"
    main(["generate-job", "--model", "totalsegmentator", "--dataset", "user/ds", "--out", str(out_dir)])
    rc = main(["push-job", str(out_dir)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "dry run" in out
    assert '"dry_run": true' in out


def test_cli_unknown_model_returns_error_code(tmp_path, capsys):
    rc = main(["generate-job", "--model", "nope", "--dataset", "user/ds", "--out", str(tmp_path / "x")])
    assert rc == 1
    err = capsys.readouterr().err
    assert "unknown model id" in err
