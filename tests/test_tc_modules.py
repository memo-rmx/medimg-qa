"""TC module tests: synthetic phantoms + a fake TotalSegmentator (no weights, no network, no patient data)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")
pytest.importorskip("scipy")

from medimg_kaggle.adapters import MonaiLungNoduleAdapter, get_adapter
from medimg_kaggle.adapters.base import RunResult
from medimg_kaggle.modules import get_module, run_module
from medimg_kaggle.qa.tc import _ct, bmd, cac, critical, lung_nodules

SHAPE = (40, 40, 40)
SPACING = (1.0, 1.0, 1.0)


def _save(arr, path: Path, spacing=SPACING) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr.astype(np.float32), np.diag([*spacing, 1.0])), str(path))
    return path


def _ball(center, radius, shape=SHAPE):
    idx = np.indices(shape)
    d2 = sum((idx[i] - center[i]) ** 2 for i in range(3))
    return d2 <= radius**2


def _box(lo, hi, shape=SHAPE):
    m = np.zeros(shape, dtype=bool)
    m[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = True
    return m


class FakeTotalSeg:
    """Stands in for TotalSegmentatorAdapter: writes the given masks per task."""

    def __init__(self, masks_by_task: dict[str, dict[str, np.ndarray]]):
        self.masks_by_task = masks_by_task
        self.calls: list[dict] = []

    def run(self, input_path, output_dir, **opts):
        self.calls.append(opts)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, m in self.masks_by_task.get(opts["task"], {}).items():
            _save(m.astype(np.uint8), output_dir / f"{name}.nii.gz")
        return RunResult(output_path=output_dir, metadata={"task": opts["task"]})


# --------------------------------------------------------------------- registry
@pytest.mark.parametrize("mid", ["tc_lung_nodules", "tc_critical", "tc_cac", "tc_bmd"])
def test_tc_modules_registered_as_implemented(mid):
    assert get_module(mid)["status"] == "implemented"
    from medimg_kaggle.modules import registered_implementations

    assert mid in registered_implementations()


def test_licensed_task_refused_by_default(tmp_path):
    with pytest.raises(PermissionError):
        _ct.segment(tmp_path / "x.nii.gz", tmp_path, "coronary_arteries", adapter=FakeTotalSeg({}))


def test_adapter_forwards_roi_subset(tmp_path, monkeypatch):
    import sys
    import types
    from unittest.mock import MagicMock

    fn = MagicMock()
    api = types.ModuleType("totalsegmentator.python_api")
    api.totalsegmentator = fn
    pkg = types.ModuleType("totalsegmentator")
    pkg.python_api = api
    monkeypatch.setitem(sys.modules, "totalsegmentator", pkg)
    monkeypatch.setitem(sys.modules, "totalsegmentator.python_api", api)
    ct = _save(np.zeros((4, 4, 4)), tmp_path / "ct.nii.gz")
    from medimg_kaggle.adapters import TotalSegmentatorAdapter

    TotalSegmentatorAdapter().run(ct, tmp_path / "o", task="total", roi_subset=["heart"])
    assert fn.call_args.kwargs["roi_subset"] == ["heart"]
    assert "license_number" not in fn.call_args.kwargs


# --------------------------------------------------------------------- nodules
def test_nodule_measurements_from_mask(tmp_path):
    ct = _save(np.full(SHAPE, -850.0), tmp_path / "ct.nii.gz")
    vol = _ct.load_ct(ct)
    mask = _ball((10, 10, 10), 4) | _ball((28, 28, 28), 2)
    nods = lung_nodules.nodules_from_mask(mask, vol, min_diameter_mm=3.0)
    assert len(nods) == 2
    big = nods[0]
    assert big["id"] == 1
    assert big["equivalent_diameter_mm"] == pytest.approx(8.0, abs=0.6)
    assert big["mean_diameter_mm"] == pytest.approx(8.0, abs=1.0)
    assert big["centroid_mm"] == pytest.approx([10, 10, 10], abs=0.1)


def test_follow_up_matching_new_grown_resolved():
    cur = [
        {"id": 1, "centroid_mm": [10, 10, 10], "mean_diameter_mm": 9.0, "volume_mm3": 380.0},
        {"id": 2, "centroid_mm": [50, 50, 50], "mean_diameter_mm": 4.0, "volume_mm3": 33.0},
        {"id": 3, "centroid_mm": [-20, 0, 0], "mean_diameter_mm": 5.0, "volume_mm3": 65.0},
    ]
    prior = [
        {"id": 1, "centroid_mm": [11, 9, 10], "mean_diameter_mm": 6.0, "volume_mm3": 113.0},
        {"id": 2, "centroid_mm": [-21, 1, 0], "mean_diameter_mm": 5.2, "volume_mm3": 70.0},
        {"id": 3, "centroid_mm": [90, 90, 90], "mean_diameter_mm": 4.0, "volume_mm3": 33.0},
    ]
    fu = lung_nodules.compare_with_prior(cur, prior, interval_days=180)
    st = {n["current_id"]: n["status"] for n in fu["nodules"]}
    assert st == {1: "grown", 2: "new", 3: "stable"}
    assert fu["resolved_prior_ids"] == [3]
    grown = fu["nodules"][0]
    assert grown["volume_doubling_time_days"] == pytest.approx(180 * math.log(2) / math.log(380 / 113), abs=1)


def test_follow_up_uses_lung_centroid_alignment():
    cur = [{"id": 1, "centroid_mm": [110, 110, 110], "mean_diameter_mm": 6.0, "volume_mm3": 113.0}]
    prior = [{"id": 1, "centroid_mm": [10, 10, 10], "mean_diameter_mm": 6.0, "volume_mm3": 113.0}]
    raw = lung_nodules.compare_with_prior(cur, prior)
    assert raw["nodules"][0]["status"] == "new"
    aligned = lung_nodules.compare_with_prior(cur, prior, current_ref_mm=[100, 100, 100], prior_ref_mm=[0, 0, 0])
    assert aligned["nodules"][0]["status"] == "stable"


def test_tc_lung_nodules_end_to_end_with_prior(tmp_path):
    ct = _save(np.full(SHAPE, -850.0), tmp_path / "ct.nii.gz")
    lung = _box((2, 2, 2), (38, 38, 38))
    fake = FakeTotalSeg({"lung_nodules": {"lung": lung, "lung_nodules": _ball((15, 15, 15), 5)}})
    prior = {"nodules": [{"id": 1, "centroid_mm": [15, 15, 15], "mean_diameter_mm": 6.0, "volume_mm3": 113}],
             "lung_centroid_mm": [19.5, 19.5, 19.5]}  # fmt: skip
    out = run_module("tc_lung_nodules", ct, output_dir=tmp_path / "o", adapter=fake, prior_nodules=prior, order=None)
    assert out["n_nodules"] == 1
    assert out["nodules"][0]["size_category"] == ">8mm"
    assert out["follow_up"]["nodules"][0]["status"] == "grown"
    assert out["follow_up"]["alignment"].startswith("lung-centroid")
    assert json.loads(Path(out["output_path"]).read_text())["module"] == "tc_lung_nodules"
    assert fake.calls[0]["task"] == "lung_nodules"


def test_tc_lung_nodules_monai_backend_parses_boxes(tmp_path):
    ct = _save(np.zeros((8, 8, 8)), tmp_path / "ct.nii.gz")
    cmds = []

    def fake_runner(cmd, **kw):
        cmds.append(cmd)
        if cmd[3] == "download":
            cfg = Path(cmd[-1]) / "lung_nodule_ct_detection" / "configs"
            cfg.mkdir(parents=True)
            (cfg / "inference.json").write_text("{}")
        else:
            out = Path(cmd[cmd.index("--output_dir") + 1]) / cmd[cmd.index("--output_filename") + 1]
            out.write_text(json.dumps([{"box": [[1, 2, 3, 10, 8, 9], [5, 5, 5, 4, 4, 4]], "label": [0, 0],
                                        "label_scores": [0.9, 0.1], "image": "ct"}]))  # fmt: skip

    out = lung_nodules.run(ct, tmp_path / "o", backend="monai", adapter=MonaiLungNoduleAdapter(runner=fake_runner))
    assert [c[3] for c in cmds] == ["download", "run"]
    assert "--whether_raw_luna16" in cmds[1]
    assert out["n_nodules"] == 1  # low-score box dropped
    n = out["nodules"][0]
    assert n["long_axis_mm"] == 10 and n["short_axis_mm"] == 8 and n["score"] == 0.9


def test_get_adapter_lung_nodule_is_real():
    assert isinstance(get_adapter("lung-nodule"), MonaiLungNoduleAdapter)


# --------------------------------------------------------------------- critical
def _chest_phantom():
    """Thorax: cavity box, two lungs, a mediastinum strip; air = -1000 HU outside lungs on the right."""
    ct = np.full(SHAPE, 40.0)
    cavity = _box((4, 4, 4), (36, 36, 36))
    lung_r = _box((22, 8, 8), (30, 32, 32))  # +x = patient right (RAS)
    lung_l = _box((6, 8, 8), (18, 32, 32))
    med = _box((18, 4, 4), (22, 36, 36))
    ct[lung_r | lung_l] = -850.0
    ptx = _box((30, 8, 8), (36, 32, 32)) & cavity  # pleural air lateral to the right lung
    ct[ptx] = -1000.0
    return ct, cavity, lung_r, lung_l, med


def test_tc_critical_flags_right_pneumothorax_and_no_ich_without_brain(tmp_path):
    ct, cavity, lung_r, lung_l, med = _chest_phantom()
    arteries = _box((23, 14, 14), (30, 20, 26))
    ct[arteries] = 350.0
    ct[25:29, 15:19, 17:23] = 50.0  # low-HU filling defect inside the opacified artery
    path = _save(ct, tmp_path / "ct.nii.gz")
    fake = FakeTotalSeg(
        {
            "total": {"lung_upper_lobe_right": lung_r, "lung_upper_lobe_left": lung_l},
            "trunk_cavities": {"thoracic_cavity": cavity, "mediastinum": med},
            "lung_vessels": {"lung_arteries": arteries},
        }
    )
    out = critical.run(path, tmp_path / "o", adapter=fake)
    f = out["findings"]
    assert f["ich"]["status"] == "not_assessable"
    assert f["pneumothorax"]["status"] == "flag"
    assert f["pneumothorax"]["flagged_sides"] == ["right"]
    assert f["pe"]["status"] == "flag" and f["pe"]["n_filling_defects"] >= 1
    assert out["any_flag"] and all(r["validated"] is False for r in f.values())
    assert "cerebral_bleed" not in [c["task"] for c in fake.calls]


def test_tc_critical_pe_not_assessable_without_contrast_and_no_ptx(tmp_path):
    ct, cavity, lung_r, lung_l, med = _chest_phantom()
    ct[30:36] = 40.0  # remove the pleural air
    arteries = _box((23, 14, 14), (30, 20, 26))
    path = _save(ct, tmp_path / "ct.nii.gz")
    fake = FakeTotalSeg(
        {
            "total": {"lung_upper_lobe_right": lung_r, "lung_upper_lobe_left": lung_l},
            "trunk_cavities": {"thoracic_cavity": cavity, "mediastinum": med},
            "lung_vessels": {"lung_arteries": arteries},
        }
    )
    out = critical.run(path, tmp_path / "o", adapter=fake, findings=["pneumothorax", "pe"])
    assert out["findings"]["pneumothorax"]["status"] == "no_flag"
    assert out["findings"]["pe"]["status"] == "not_assessable"
    assert not out["any_flag"]


def test_tc_critical_ich(tmp_path):
    ct = np.full(SHAPE, 30.0)
    brain = _ball((20, 20, 20), 15)
    bleed = _ball((20, 20, 25), 6)  # ~0.9 mL
    ct[bleed] = 70.0
    path = _save(ct, tmp_path / "ct.nii.gz")
    fake = FakeTotalSeg({"total": {"brain": brain}, "cerebral_bleed": {"intracerebral_hemorrhage": bleed}})
    out = critical.run(path, tmp_path / "o", adapter=fake, findings=["ich"])
    ich = out["findings"]["ich"]
    assert ich["status"] == "flag" and ich["intraparenchymal_hemorrhage_ml"] == pytest.approx(0.9, abs=0.1)
    out2 = critical.run(path, tmp_path / "o2", adapter=fake, findings=["ich"], ich_min_ml=5)
    assert out2["findings"]["ich"]["status"] == "no_flag"


def test_tc_critical_rejects_unknown_finding(tmp_path):
    with pytest.raises(ValueError):
        critical.run(tmp_path / "x.nii.gz", tmp_path / "o", findings=["stroke"])


# --------------------------------------------------------------------- CAC
@pytest.mark.parametrize("hu,w", [(129, 0), (130, 1), (250, 2), (399, 3), (400, 4), (900, 4)])
def test_density_weight(hu, w):
    assert cac.density_weight(hu) == w


def test_agatston_known_value(tmp_path):
    # 3 mm slices, 0.5 mm pixels: 2 slices x 4x4 px lesion (4 mm2) with peak 450 -> 2 x 4 x 4 = 32.
    sp = (0.5, 0.5, 3.0)
    ct = np.full((20, 20, 6), 40.0)
    ct[5:9, 5:9, 2:4] = 300.0
    ct[6, 6, 2:4] = 450.0
    ct[15, 15, 1] = 600.0  # 0.25 mm2 speck < 1 mm2 -> ignored
    vol = _ct.load_ct(_save(ct, tmp_path / "ct.nii.gz", spacing=sp))
    res = cac.agatston(vol, np.ones(ct.shape, dtype=bool))
    assert res["agatston_score"] == pytest.approx(32.0)
    assert res["category"] == "11-100 (mild)"
    assert res["n_lesion_slices"] == 2


def test_tc_cac_heart_region_excludes_aorta_and_bone(tmp_path):
    ct = np.full(SHAPE, 40.0)
    heart = _ball((20, 20, 20), 8)
    aorta = _box((20, 30, 10), (24, 34, 30))
    sternum = _box((18, 36, 10), (22, 39, 30))
    ct[27:29, 20:22, 18:21] = 500.0  # coronary-like calcification on the heart surface
    ct[aorta] = 600.0  # aortic calcium must be excluded
    ct[sternum] = 700.0  # bone must be excluded
    path = _save(ct, tmp_path / "ct.nii.gz")
    fake = FakeTotalSeg({"total": {"heart": heart, "aorta": aorta, "sternum": sternum}})
    out = cac.run(path, tmp_path / "o", adapter=fake)
    assert out["status"] == "ok"
    # 3 slices x 4 mm2 x weight 4, scaled by 1 mm / 3 mm = 16
    assert out["agatston_score"] == pytest.approx(16.0)
    assert out["validated"] is False
    assert "roi_subset" in fake.calls[0] and "heart" in fake.calls[0]["roi_subset"]


def test_tc_cac_contrast_not_assessable_and_coronary_gated(tmp_path):
    ct = np.full(SHAPE, 300.0)
    heart = _ball((20, 20, 20), 8)
    path = _save(ct, tmp_path / "ct.nii.gz")
    fake = FakeTotalSeg({"total": {"heart": heart}})
    assert cac.run(path, tmp_path / "o", adapter=fake)["status"] == "not_assessable"
    ct2 = _save(np.full(SHAPE, 40.0), tmp_path / "ct2.nii.gz")
    with pytest.raises(PermissionError):
        cac.run(ct2, tmp_path / "o2", adapter=fake, region="coronary")


# --------------------------------------------------------------------- BMD
@pytest.mark.parametrize("hu,label", [(90, "osteoporosis_likely"), (140, "low_bmd_possible"), (200, "normal_likely")])
def test_bmd_classify(hu, label):
    assert bmd.classify(hu) == label


def _spine_phantom(body_hu: float, cortex_hu: float = 600.0, arch_hu: float = 400.0):
    ct = np.full(SHAPE, 20.0)
    vert = _box((12, 12, 10), (28, 34, 30))  # y 12..34: body anterior (y>=23), arch posterior
    ct[vert] = cortex_hu
    ct[15:25, 23:31, 13:27] = body_hu  # trabecular core of the anterior half
    ct[12:28, 12:22, 10:30] = arch_hu
    return ct, vert


def test_tc_bmd_end_to_end_osteoporosis(tmp_path):
    ct, vert = _spine_phantom(body_hu=95.0)
    path = _save(ct, tmp_path / "ct.nii.gz")
    fake = FakeTotalSeg({"total": {"vertebrae_L1": vert}})
    out = run_module("tc_bmd", path, output_dir=tmp_path / "o", adapter=fake, order={"x": 1})
    assert out["status"] == "ok" and out["level_used"] == "vertebrae_L1"
    assert out["trabecular_hu"] == pytest.approx(95.0, abs=1.0)
    assert out["classification"] == "osteoporosis_likely"


def test_tc_bmd_falls_back_to_t12_and_not_assessable(tmp_path):
    ct, vert = _spine_phantom(body_hu=220.0)
    path = _save(ct, tmp_path / "ct.nii.gz")
    out = bmd.run(path, tmp_path / "o", adapter=FakeTotalSeg({"total": {"vertebrae_T12": vert}}))
    assert out["level_used"] == "vertebrae_T12" and out["classification"] == "normal_likely"
    assert "caveat_level" in out
    none = bmd.run(path, tmp_path / "o2", adapter=FakeTotalSeg({}))
    assert none["status"] == "not_assessable"
