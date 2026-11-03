"""Verify catalog loading still works when the package is copied flat into a
Kaggle job directory (no models/catalog.yaml two levels up), as jobs.generate_job
produces.
"""

from __future__ import annotations

import subprocess
import sys

from medimg_kaggle.jobs import generate_job


def test_bundled_job_dir_can_load_catalog(tmp_path):
    job_dir = generate_job("totalsegmentator", "user/ds", tmp_path / "jobs" / "bundle-check")

    script = (
        "import sys; sys.path.insert(0, '.'); "
        "from medimg_kaggle.catalog import get_model; "
        "m = get_model('totalsegmentator'); "
        "print(m['upstream_repo'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=job_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "wasserth/TotalSegmentator" in proc.stdout
