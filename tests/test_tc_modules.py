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
from medimg_kaggle.qa import contract, export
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


#: Structures upstream writes per task with ml=False (one file each, even if empty).
TASK_STRUCTURES = {
    "lung_nodules": ["lung", "lung_nodules"],
    "cerebral_bleed": ["intracerebral_hemorrhage"],
    "trunk_cavities": ["abdominal_cavity", "thoracic_cavity", "pericardium", "mediastinum"],
    "lung_vessels": ["lung_arteries", "lung_veins", "lung_airways", "lung_airways_wall"],
    "coronary_arteries": ["coronary_arteries"],
}


class FakeTotalSeg:
    """Stands in for TotalSegmentatorAdapter, mimicking upstream ml=False output.

    Writes one file per structure of the task (``roi_subset`` for ``total``),
    on the input CT's grid; structures without a given mask are written empty.
    ``drop`` simulates missing outputs; ``mask_affine`` a grid mismatch.
    """

    def __init__(self, masks_by_task, drop=(), mask_affine=None):
        self.masks_by_task = masks_by_task
        self.drop = set(drop)
        self.mask_affine = mask_affine
        self.calls: list[dict] = []

    def run(self, input_path, output_dir, **opts):
        self.calls.append(opts)
        task = opts["task"]
        ref = nib.load(str(input_path))
        affine = ref.affine if self.mask_affine is None else self.mask_affine
        given = self.masks_by_task.get(task, {})
        names = opts.get("roi_subset") or TASK_STRUCTURES.get(task) or list(given)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for name in set(names) | set(given):
            if name in self.drop:
                continue
            m = given.get(name, np.zeros(ref.shape[:3], dtype=bool))
            nib.save(nib.Nifti1Image(m.astype(np.uint8), affine), str(output_dir / f"{name}.nii.gz"))
        return RunResult(output_path=output_dir, metadata={"task": task})


# --------------------------------------------------------------------- registry
@pytest.mark.parametrize("mid", ["tc_lung_nodules", "tc_critical", "tc_cac", "tc_bmd"])
def test_tc_modules_registered_as_implemented(mid):
    assert get_module(mid)["status"] == "implemented"
    from medimg_kaggle.modules import registered_implementations

    assert mid in registered_implementations()


@pytest.mark.parametrize("key", [None, "", "   "])
def test_licensed_task_requires_upstream_license_number(tmp_path, key):
    """No opt-in of ours: the only requirement is upstream's license key (clear error, no paths)."""
    fake = FakeTotalSeg({})
    secret = tmp_path / "SYNTHPATIENT_1.2.840.99999" / "x.nii.gz"
    with pytest.raises(ValueError, match="license_number") as e:
        _ct.segment(secret, tmp_path, "coronary_arteries", license_number=key, adapter=fake)
    assert fake.calls == []  # refused before running anything
    assert str(secret) not in str(e.value) and "SYNTHPATIENT" not in str(e.value)


def test_licensed_task_with_key_runs_and_open_tasks_never_get_key(tmp_path):
    ct = _save(np.zeros((6, 6, 6)), tmp_path / "ct.nii.gz")
    fake = FakeTotalSeg({})
    _ct.segment(ct, tmp_path / "a", "coronary_arteries", license_number="aca_123", adapter=fake)
    assert fake.calls[-1]["license_number"] == "aca_123"
    _ct.segment(ct, tmp_path / "b", "total", roi_subset=["heart"], license_number="aca_123", adapter=fake)
    assert fake.calls[-1]["license_number"] is None
    with pytest.raises(TypeError):  # the old opt-in no longer exists in _ct.segment
        _ct.segment(ct, tmp_path / "c", "coronary_arteries", allow_licensed=True, license_number="aca_1", adapter=fake)


def test_cac_coronary_with_license_number_runs_without_opt_in(tmp_path):
    ct = np.full(SHAPE, 40.0)
    heart = _ball((20, 20, 20), 8)
    cor = _box((27, 20, 18), (29, 22, 21))
    ct[cor] = 500.0
    path = _save(ct, tmp_path / "ct.nii.gz")
    fake = FakeTotalSeg({"total": {"heart": heart}, "coronary_arteries": {"coronary_arteries": cor}})
    out = cac.run(path, tmp_path / "o", adapter=fake, region="coronary", license_number="aca_1")
    assert out["status"] == "ok" and out["agatston_score"] > 0
    assert out["requires_validation"] is False
    assert fake.calls[-1]["task"] == "coronary_arteries" and fake.calls[-1]["license_number"] == "aca_1"
    # the old opt-in is accepted and ignored (same result)
    old = cac.run(path, tmp_path / "o1", adapter=fake, region="coronary", allow_licensed=False, license_number="aca_1")
    assert old["agatston_score"] == out["agatston_score"]
    n_calls = len(fake.calls)
    for kw in ({}, {"allow_licensed": True}):
        with pytest.raises(ValueError, match="license_number") as e:
            cac.run(path, tmp_path / "o2", adapter=fake, region="coronary", **kw)
        assert str(tmp_path) not in str(e.value)
    assert len(fake.calls) == n_calls  # fails before any segmentation


# --------------------------------------------------------------------- mask geometry / missing
def _ct_and_mask(tmp_path, mask_affine, mask_shape=(10, 10, 10)):
    ct = _save(np.zeros((10, 10, 10)), tmp_path / "ct.nii.gz")
    m = np.zeros(mask_shape, dtype=np.uint8)
    m[2:5, 2:5, 2:5] = 1
    mp = tmp_path / "m.nii.gz"
    nib.save(nib.Nifti1Image(m, mask_affine), str(mp))
    return _ct.load_ct(ct), mp


def test_load_mask_same_grid_ok(tmp_path):
    vol, mp = _ct_and_mask(tmp_path, np.eye(4))
    assert _ct.load_mask(mp, vol).sum() == 27


@pytest.mark.parametrize(
    "affine,match",
    [
        (np.diag([2.0, 1.0, 1.0, 1.0]), "spacing"),
        (np.diag([-1.0, 1.0, 1.0, 1.0]), "orientation"),
        (np.array([[1, 0, 0, 5.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]), "affine"),
    ],
)
def test_load_mask_rejects_same_shape_different_grid(tmp_path, affine, match):
    vol, mp = _ct_and_mask(tmp_path, affine)
    with pytest.raises(_ct.MaskGeometryError, match=match):
        _ct.load_mask(mp, vol)


def test_load_mask_rejects_shape_and_explicit_resample(tmp_path):
    # Mask on a 2 mm grid covering the same field of view as the 1 mm CT.
    vol, mp = _ct_and_mask(tmp_path, np.diag([2.0, 2.0, 2.0, 1.0]), mask_shape=(5, 5, 5))
    with pytest.raises(_ct.MaskGeometryError, match="shape"):
        _ct.load_mask(mp, vol)
    res = _ct.load_mask(mp, vol, resample=True)
    assert res.shape == vol.data.shape and res.any()


def test_missing_mask_raises_but_empty_mask_is_valid(tmp_path):
    vol, mp = _ct_and_mask(tmp_path, np.eye(4))
    with pytest.raises(_ct.MissingMaskError):
        _ct.load_mask(tmp_path / "nope.nii.gz", vol)
    with pytest.raises(_ct.MissingMaskError):
        _ct.load_mask(None, vol)
    empty = tmp_path / "empty.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((10, 10, 10), np.uint8), np.eye(4)), str(empty))
    assert not _ct.load_mask(empty, vol).any()


def test_modules_report_missing_masks_as_not_assessable(tmp_path):
    ct, cavity, lung_r, lung_l, med = _chest_phantom()
    path = _save(ct, tmp_path / "ct.nii.gz")
    masks = {
        "total": {"lung_upper_lobe_right": lung_r, "lung_upper_lobe_left": lung_l},
        "trunk_cavities": {"thoracic_cavity": cavity, "mediastinum": med},
    }
    out = critical.run(path, tmp_path / "c", adapter=FakeTotalSeg(masks, drop={"thoracic_cavity"}))
    assert out["findings"]["pneumothorax"]["status"] == "not_assessable"
    assert "missing" in out["findings"]["pneumothorax"]["reason"]
    out = critical.run(path, tmp_path / "c2", adapter=FakeTotalSeg(masks, drop={"brain"}))
    assert {r["status"] for r in out["findings"].values()} == {"not_assessable"}
    out = lung_nodules.run(path, tmp_path / "n", adapter=FakeTotalSeg({}, drop={"lung_nodules"}))
    assert out["status"] == "not_assessable" and out["nodules"] == []
    out = cac.run(path, tmp_path / "k", adapter=FakeTotalSeg({"total": {"heart": _ball((20, 20, 20), 8)}}, drop={"aorta"}))
    assert out["status"] == "not_assessable" and "aorta" in out["reason"]
    out = bmd.run(path, tmp_path / "b", adapter=FakeTotalSeg({}, drop={"vertebrae_L1"}))
    assert out["status"] == "not_assessable"
    assert out["levels"]["vertebrae_L1"]["status"] == "mask_missing"
    assert out["levels"]["vertebrae_T12"]["status"] == "not_in_fov"


def test_modules_report_grid_mismatch_as_not_assessable(tmp_path):
    path = _save(np.full(SHAPE, -850.0), tmp_path / "ct.nii.gz")
    shifted = np.diag([1.0, 1.0, 1.0, 1.0])
    shifted[0, 3] = 3.0
    out = lung_nodules.run(path, tmp_path / "n", adapter=FakeTotalSeg({}, mask_affine=shifted))
    assert out["status"] == "not_assessable" and "affine" in out["reason"]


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


CUR_ID = {"patient_pseudo_id": "pt-00000000000000aa", "study_pseudo_id": "st-0000000000000002"}
PRIOR_ID = {"patient_pseudo_id": "pt-00000000000000aa", "study_pseudo_id": "st-0000000000000001"}


def test_tc_lung_nodules_end_to_end_with_prior(tmp_path):
    ct = _save(np.full(SHAPE, -850.0), tmp_path / "ct.nii.gz")
    lung = _box((2, 2, 2), (38, 38, 38))
    fake = FakeTotalSeg({"lung_nodules": {"lung": lung, "lung_nodules": _ball((15, 15, 15), 5)}})
    prior = {"nodules": [{"id": 1, "centroid_mm": [15, 15, 15], "mean_diameter_mm": 6.0, "volume_mm3": 113}],
             "lung_centroid_mm": [19.5, 19.5, 19.5], "identity": PRIOR_ID}  # fmt: skip
    out = run_module("tc_lung_nodules", ct, output_dir=tmp_path / "o", adapter=fake, prior_nodules=prior,
                     identity=CUR_ID, order=None)  # fmt: skip
    assert out["n_nodules"] == 1
    assert out["identity"] == CUR_ID and out["follow_up_identity"]["status"] == "verified"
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
    assert f["pneumothorax"]["requires_validation"] is True and f["pe"]["requires_validation"] is True
    assert f["ich"]["requires_validation"] is False
    assert out["requires_validation"] == ["pe", "pneumothorax"]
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
    assert out["validated"] is False and out["requires_validation"] is True
    assert "proxy" in out["validation_note"]
    assert "roi_subset" in fake.calls[0] and "heart" in fake.calls[0]["roi_subset"]


def test_tc_cac_contrast_not_assessable_and_coronary_needs_key(tmp_path):
    ct = np.full(SHAPE, 300.0)
    heart = _ball((20, 20, 20), 8)
    path = _save(ct, tmp_path / "ct.nii.gz")
    fake = FakeTotalSeg({"total": {"heart": heart}})
    assert cac.run(path, tmp_path / "o", adapter=fake)["status"] == "not_assessable"
    ct2 = _save(np.full(SHAPE, 40.0), tmp_path / "ct2.nii.gz")
    with pytest.raises(ValueError, match="license_number"):  # upstream needs a key, not an opt-in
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


# --------------------------------------------------------------------- catalog license contract
_HEDGE = ("unknown", "verify", "confirm", "unverified", "tentative")
TC_LICENSE_IDS = ["totalsegmentator", "lung-nodule", "rsna_ich", "rsna_pe", "coronary_calcium", "opportunistic_bmd"]


@pytest.mark.parametrize("model_id", TC_LICENSE_IDS)
def test_tc_catalog_license_source_contract(model_id):
    """Mirrors common_license_audit: license_source = list of http(s) URLs + license_verified date."""
    import re

    from medimg_kaggle.catalog import get_model

    entry = get_model(model_id)
    src = entry.get("license_source")
    assert isinstance(src, list) and src, model_id
    assert all(isinstance(u, str) and re.fullmatch(r"https://\S+", u) for u in src), src
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(entry.get("license_verified", ""))), model_id
    if entry["license_flags"] == ["none"]:
        text = str(entry["license_weights"]).lower()
        assert not any(re.search(rf"\b{h}\b", text) for h in _HEDGE), (model_id, text)


def test_tc_modules_do_not_depend_on_unvetted_rsna_models():
    for mid in ("tc_lung_nodules", "tc_critical", "tc_cac", "tc_bmd"):
        assert not {"rsna_ich", "rsna_pe", "rsna_pneumothorax"} & set(get_module(mid)["models"])


def test_tc_cac_gated_model_is_optional_only():
    from medimg_kaggle.catalog import get_model

    mod = get_module("tc_cac")
    assert "coronary_calcium" not in mod["models"]
    assert mod["optional_models"] == ["coronary_calcium"]
    assert "gated" in get_model("coronary_calcium")["license_flags"]


# --------------------------------------------------------------------- identity gate + no paths in messages
def _nodule_fixture(tmp_path):
    ct = _save(np.full(SHAPE, -850.0), tmp_path / "ct.nii.gz")
    fake = FakeTotalSeg({"lung_nodules": {"lung": _box((2, 2, 2), (38, 38, 38)), "lung_nodules": _ball((15, 15, 15), 5)}})
    prior = {"nodules": [{"id": 1, "centroid_mm": [15, 15, 15], "mean_diameter_mm": 6.0, "volume_mm3": 113}],
             "lung_centroid_mm": [19.5, 19.5, 19.5]}  # fmt: skip
    return ct, fake, prior


@pytest.mark.parametrize(
    "cur,pri,why",
    [
        (None, PRIOR_ID, "missing current.patient_pseudo_id, current.study_pseudo_id"),
        (CUR_ID, None, "missing prior.patient_pseudo_id, prior.study_pseudo_id"),
        ({"study_pseudo_id": "st-0000000000000002"}, PRIOR_ID, "missing current.patient_pseudo_id"),
        (CUR_ID, {"patient_pseudo_id": "pt-00000000000000aa"}, "missing prior.study_pseudo_id"),
        (CUR_ID, {**PRIOR_ID, "patient_pseudo_id": "pt-00000000000000bb"}, "different patients"),
        (CUR_ID, {**PRIOR_ID, "study_pseudo_id": CUR_ID["study_pseudo_id"]}, "same study_pseudo_id"),
        ({**CUR_ID, "study_pseudo_id": "1.2.840.113619.2.55.3"}, PRIOR_ID, "raw DICOM UID"),
        (CUR_ID, {**PRIOR_ID, "patient_pseudo_id": "12345.678"}, "raw DICOM UID"),
    ],
)
def test_lung_nodule_growth_rejected_without_valid_identity(tmp_path, cur, pri, why):
    ct, fake, prior = _nodule_fixture(tmp_path)
    if pri is not None:
        prior["identity"] = pri
    out = lung_nodules.run(ct, tmp_path / "o", adapter=fake, prior_nodules=prior, identity=cur, interval_days=180)
    fu = out["follow_up"]
    assert fu["status"] == "rejected" and why in fu["reason"]
    assert "nodules" not in fu and "volume_doubling_time_days" not in json.dumps(out)
    # the reason never echoes the identifiers themselves
    for ident in (cur or {}, pri or {}):
        for v in ident.values():
            assert v not in fu["reason"]
    # an invalid current identity is never exported
    if cur is not CUR_ID:
        assert "identity" not in out


def test_lung_nodule_growth_computed_with_valid_identity(tmp_path):
    ct, fake, prior = _nodule_fixture(tmp_path)
    out = lung_nodules.run(ct, tmp_path / "o", adapter=fake, prior_nodules=prior, prior_identity=PRIOR_ID,
                           identity=CUR_ID, interval_days=180)  # fmt: skip
    fu = out["follow_up"]
    assert fu["status"] == "ok" and fu["nodules"][0]["status"] == "grown"
    assert fu["nodules"][0]["volume_doubling_time_days"] > 0
    assert out["follow_up_identity"]["current_study_pseudo_id"] == CUR_ID["study_pseudo_id"]


def test_lung_nodule_prior_path_not_run_when_identity_invalid(tmp_path):
    ct, fake, _ = _nodule_fixture(tmp_path)
    out = lung_nodules.run(ct, tmp_path / "o", adapter=fake, prior_path=ct, identity=CUR_ID, prior_identity=CUR_ID)
    assert out["follow_up"]["status"] == "rejected"
    assert len(fake.calls) == 1  # the prior study was never segmented


def test_lung_nodule_follow_up_accepts_contract_pseudonyms(tmp_path, monkeypatch):
    monkeypatch.setenv(contract.PSEUDO_KEY_ENV, "synthetic-test-key")
    pt = contract.pseudonymize("SYNTH-PATIENT", "pt")
    cur = {"patient_pseudo_id": pt, "study_pseudo_id": contract.pseudonymize("1.2.3.4", "st")}
    pri = {"patient_pseudo_id": pt, "study_pseudo_id": contract.pseudonymize("1.2.3.5", "st")}
    ct, fake, prior = _nodule_fixture(tmp_path)
    out = lung_nodules.run(ct, tmp_path / "o", adapter=fake, prior_nodules=prior, identity=cur, prior_identity=pri)
    assert out["follow_up"]["status"] == "ok" and out["identity"] == cur


SECRET_NAME = "SYNTHPATIENT_1.2.840.99999"


def _assert_no_path(text, path):
    assert str(path) not in text and SECRET_NAME not in text and str(path.parent) not in text


def test_ct_errors_never_contain_paths(tmp_path):
    d = tmp_path / SECRET_NAME
    d.mkdir()
    missing = d / f"{SECRET_NAME}.nii.gz"
    with pytest.raises(FileNotFoundError) as e:
        _ct.prepare_ct(missing, tmp_path / "w")
    _assert_no_path(str(e.value), missing)
    odd = d / f"{SECRET_NAME}.txt"
    odd.write_text("x")
    with pytest.raises(ValueError) as e:
        _ct.prepare_ct(odd, tmp_path / "w")
    _assert_no_path(str(e.value), odd)

    ct = _save(np.zeros((10, 10, 10)), d / "ct.nii.gz")
    vol = _ct.load_ct(ct)
    with pytest.raises(_ct.MissingMaskError) as e:
        _ct.load_mask(missing, vol)
    _assert_no_path(str(e.value), missing)
    with pytest.raises(_ct.MissingMaskError) as e:
        _ct.require_mask({"lung": missing}, "lung", vol)
    _assert_no_path(str(e.value), missing)
    bad = d / f"{SECRET_NAME}_mask.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((10, 10, 10), np.uint8), np.diag([2.0, 1, 1, 1])), str(bad))
    for call in (lambda: _ct.load_mask(bad, vol), lambda: _ct.require_mask({"lung": bad}, "lung", vol)):
        with pytest.raises(_ct.MaskGeometryError) as e:
            call()
        _assert_no_path(str(e.value), bad)


def test_module_reasons_never_contain_paths(tmp_path):
    d = tmp_path / SECRET_NAME
    ct = _chest_phantom()[0]
    path = _save(ct, d / f"{SECRET_NAME}.nii.gz")
    shifted = np.eye(4)
    shifted[0, 3] = 3.0
    outs = [
        lung_nodules.run(path, d / "n", adapter=FakeTotalSeg({}, drop={"lung_nodules"})),
        lung_nodules.run(path, d / "n2", adapter=FakeTotalSeg({}, mask_affine=shifted)),
        critical.run(path, d / "c", adapter=FakeTotalSeg({}, drop={"brain"})),
        cac.run(path, d / "k", adapter=FakeTotalSeg({"total": {"heart": _ball((20, 20, 20), 8)}}, drop={"aorta"})),
        bmd.run(path, d / "b", adapter=FakeTotalSeg({}, drop={"vertebrae_L1"})),
        bmd.run(path, d / "b2", adapter=FakeTotalSeg({}, mask_affine=shifted)),
    ]
    for out in outs:
        dump = json.dumps({k: v for k, v in out.items() if k != "output_path"})
        assert "not_assessable" in dump or "mask_" in dump
        _assert_no_path(dump, path)


def test_monai_adapter_errors_never_contain_paths(tmp_path):
    d = tmp_path / SECRET_NAME
    d.mkdir()
    missing = d / f"{SECRET_NAME}.nii.gz"
    with pytest.raises(FileNotFoundError) as e:
        MonaiLungNoduleAdapter(runner=lambda *a, **k: None).run(missing, tmp_path / "o")
    _assert_no_path(str(e.value), missing)
    ct = _save(np.zeros((4, 4, 4)), missing)
    bundle = tmp_path / "bundles" / "lung_nodule_ct_detection" / "configs"
    bundle.mkdir(parents=True)
    (bundle / "inference.json").write_text("{}")
    with pytest.raises(RuntimeError) as e:  # runner writes nothing
        MonaiLungNoduleAdapter(runner=lambda *a, **k: None).run(ct, d / "out", bundle_dir=tmp_path / "bundles")
    _assert_no_path(str(e.value), ct)


# --------------------------------------------------------------------- export allowlist (qa/export.py)
def _tc_outputs(tmp_path):
    """Synthetic outputs of every TC module, in ok / flagged / not_assessable / rejected states."""
    outs = []
    ct, fake, prior = _nodule_fixture(tmp_path)
    shifted = np.eye(4)
    shifted[0, 3] = 3.0
    d = tmp_path / "ln"
    outs += [
        ("tc_lung_nodules", d / "ok", lung_nodules.run(ct, d / "ok", adapter=fake, prior_nodules={**prior, "identity": PRIOR_ID},
                                                       identity=CUR_ID, interval_days=180)),
        ("tc_lung_nodules", d / "rej", lung_nodules.run(ct, d / "rej", adapter=fake, prior_nodules=prior, identity=CUR_ID)),
        ("tc_lung_nodules", d / "na", lung_nodules.run(ct, d / "na", adapter=FakeTotalSeg({}, mask_affine=shifted))),
    ]
    chest, cavity, lung_r, lung_l, med = _chest_phantom()
    arteries = _box((23, 14, 14), (30, 20, 26))
    chest[arteries] = 350.0
    chest[25:29, 15:19, 17:23] = 50.0
    cpath = _save(chest, tmp_path / "chest.nii.gz")
    cfake = FakeTotalSeg({"total": {"lung_upper_lobe_right": lung_r, "lung_upper_lobe_left": lung_l},
                          "trunk_cavities": {"thoracic_cavity": cavity, "mediastinum": med},
                          "lung_vessels": {"lung_arteries": arteries}})
    brain_ct = np.full(SHAPE, 30.0)
    bleed = _ball((20, 20, 25), 6)
    brain_ct[bleed] = 70.0
    bpath = _save(brain_ct, tmp_path / "brain.nii.gz")
    bfake = FakeTotalSeg({"total": {"brain": _ball((20, 20, 20), 15)}, "cerebral_bleed": {"intracerebral_hemorrhage": bleed}})
    for name, (path, fk) in {"c1": (cpath, cfake), "c2": (bpath, bfake), "c3": (cpath, FakeTotalSeg({}, drop={"brain"}))}.items():
        outs.append(("tc_critical", tmp_path / name, critical.run(path, tmp_path / name, adapter=fk)))
    heart_ct = np.full(SHAPE, 40.0)
    heart_ct[27:29, 20:22, 18:21] = 500.0
    hpath = _save(heart_ct, tmp_path / "heart.nii.gz")
    hfake = FakeTotalSeg({"total": {"heart": _ball((20, 20, 20), 8)}})
    outs += [
        ("tc_cac", tmp_path / "k1", cac.run(hpath, tmp_path / "k1", adapter=hfake)),
        ("tc_cac", tmp_path / "k2", cac.run(hpath, tmp_path / "k2", adapter=FakeTotalSeg({}, drop={"heart"}))),
        ("tc_cac", tmp_path / "k3", cac.run(hpath, tmp_path / "k3", adapter=FakeTotalSeg({"total": {"heart": _ball((20, 20, 20), 8)}},
                                                                                         drop={"aorta"}))),
    ]
    spine, vert = _spine_phantom(body_hu=95.0)
    spath = _save(spine, tmp_path / "spine.nii.gz")
    outs += [
        ("tc_bmd", tmp_path / "b1", bmd.run(spath, tmp_path / "b1", adapter=FakeTotalSeg({"total": {"vertebrae_T12": vert}}))),
        ("tc_bmd", tmp_path / "b2", bmd.run(spath, tmp_path / "b2", adapter=FakeTotalSeg({"total": {"vertebrae_L1": vert}},
                                                                                        drop={"aorta"}))),
        ("tc_bmd", tmp_path / "b3", bmd.run(spath, tmp_path / "b3", adapter=FakeTotalSeg({}, mask_affine=shifted))),
    ]
    return outs


def test_tc_module_outputs_pass_export_allowlist(tmp_path):
    outs = _tc_outputs(tmp_path)
    assert {m for m, _, _ in outs} == {"tc_lung_nodules", "tc_critical", "tc_cac", "tc_bmd"}
    for mid, out_dir, result in outs:
        assert mid in export.MODULE_SCHEMAS
        clean, redacted = export.export_structured(result, export.schema_for(module_id=mid), output_dir=out_dir)
        assert redacted == 0, (mid, result)
        assert export.REDACTED not in json.dumps(clean)
        assert not Path(clean["output_path"]).is_absolute()


def test_tc_export_redacts_injected_path_and_uid(tmp_path):
    uid = "1.2.840.113619.2.55.3.604688119"
    secret = tmp_path / SECRET_NAME / "ct.nii.gz"
    for mid, out_dir, result in _tc_outputs(tmp_path)[:1] + _tc_outputs(tmp_path / "x")[3:4]:
        bad = json.loads(json.dumps({k: v for k, v in result.items()}))
        bad["output_path"] = str(secret)  # outside the case output dir
        bad["reason"] = f"failed reading {secret} ({uid})"
        bad["module"] = uid
        bad["input_file"] = str(secret)  # not in the allowlist
        if mid == "tc_lung_nodules":
            bad["identity"] = {"patient_pseudo_id": uid, "study_pseudo_id": "st-0000000000000002"}
            bad["nodules"][0]["size_category"] = str(secret)
        clean, redacted = export.export_structured(bad, export.schema_for(module_id=mid), output_dir=out_dir)
        dump = json.dumps(clean)
        assert redacted >= 3
        assert str(secret) not in dump and SECRET_NAME not in dump and uid not in dump
        assert "input_file" not in clean and clean["output_path"] == export.REDACTED


def test_monai_adapter_metadata_passes_allowlist(tmp_path):
    ct = _save(np.zeros((4, 4, 4)), tmp_path / "ct.nii.gz")
    bundle = tmp_path / "bundles" / "lung_nodule_ct_detection" / "configs"
    bundle.mkdir(parents=True)
    (bundle / "inference.json").write_text("{}")

    def runner(cmd, **kw):
        out = Path(cmd[cmd.index("--output_dir") + 1]) / cmd[cmd.index("--output_filename") + 1]
        out.write_text("[]")

    res = MonaiLungNoduleAdapter(runner=runner).run(ct, tmp_path / "o", bundle_dir=tmp_path / "bundles", device="cpu")
    clean, redacted = export.export_structured(res.metadata, export.schema_for(model_id="lung-nodule"))
    assert redacted == 0 and clean["bundle"] == "lung_nodule_ct_detection"


def test_runner_installs_fire_for_monai_bundle():
    """El smoke test de Kaggle falló sin `fire` (CLI de `python -m monai.bundle`)."""
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("runner_reqs_tc", root / "kaggle" / "runner_template.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert "fire" in runner.PIP_REQUIREMENTS["lung-nodule"]
    from medimg_kaggle.catalog import get_model

    assert "fire" in get_model("lung-nodule")["pip_install"]
