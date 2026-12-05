"""Fast tests on a synthetic scene plus, when the data is there, the classical path on the real photos."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cadcheck.data import load_case, parse_part_list  # noqa: E402
from cadcheck.geometry import filled, locate, shape_stats  # noqa: E402
from cadcheck.pipeline import inspect, load_config  # noqa: E402

CFG = load_config()


def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def synthetic(with_bolt=True):
    rng = np.random.default_rng(1)
    st = np.zeros((600, 800, 3), np.uint8)
    cv2.rectangle(st, (100, 100), (700, 500), (0, 0, 1), -1)
    cv2.circle(st, (400, 300), 50, (0, 0, 2), -1)
    st[100:500, 100] = (0, 0, 3)                       # 1 px sliver: not verifiable
    real = np.full((600, 800, 3), 220, np.uint8)
    cv2.rectangle(real, (100, 100), (700, 500), (90, 90, 90), -1)
    if with_bolt:
        cv2.circle(real, (400, 300), 50, (60, 60, 60), -1)
        for i in range(6):
            t = np.radians(60 * i)
            cv2.line(real, (400, 300), (int(400 + 48 * np.cos(t)), int(300 + 48 * np.sin(t))), (230, 230, 230), 8)
    real = (real + rng.normal(0, 1, real.shape)).clip(0, 255).astype(np.uint8)
    parts = [{"Name": n, "StencilValue": i} for i, n in enumerate(("plate", "bolt", "sliver", "hidden"), 1)]
    return load_case(png(real), png(real), png(st), json.dumps({"some_other_name.bmp": parts}).encode(), CFG)


def test_json_key_is_ignored_and_ambiguity_rejected():
    assert parse_part_list('{"x.bmp": [{"Name": "a"}]}') == [{"Name": "a"}]
    with pytest.raises(ValueError):
        parse_part_list('{"a": [], "b": []}')


@pytest.mark.parametrize("with_bolt, want", [(True, "PRESENT"), (False, "ABSENT")])
def test_presence_synthetic(with_bolt, want):
    rep = inspect(synthetic(with_bolt), CFG, deep=False, ps2=False)
    assert [v.status for v in rep.verdicts] == ["PRESENT", want, "NOT VISIBLE", "NOT VISIBLE"]


def test_size_mismatch_is_rejected():
    a, b = np.zeros((10, 10, 3), np.uint8), np.zeros((10, 12, 3), np.uint8)
    with pytest.raises(ValueError, match="sizes differ"):
        load_case(png(a), png(b), png(a), b'{"m": []}', CFG)


def test_locate_follows_a_moved_part():
    cad, crop = np.zeros((300, 300), np.uint8), np.full((300, 300, 3), 90, np.uint8)
    cv2.circle(cad, (150, 150), 50, 1, -1)
    cv2.circle(crop, (172, 140), 50, (200, 200, 200), -1)
    found = cv2.warpAffine(cad, locate(crop, cad), cad.shape[::-1], flags=cv2.INTER_NEAREST)
    assert np.allclose(shape_stats(filled(found))["c"], (172, 140), atol=4)


# Ground truth from looking at the photos, not from the method.
ABSENT = {"TC1_BG_00": {27}, "TC1_TestImage1": {10, 24, 27}, "TC1_TestImage2": {27}, "TC1_TestImage3": {25, 27}, "TC2_BG_00": {30, 31}}


@pytest.mark.parametrize("name", ABSENT)
def test_supplied_photos_classical(name):
    c = next(c for c in CFG["cases"].values() if name in c["images"])
    d = ROOT / c["dir"]
    if not (d / c["mask"]).exists():
        pytest.skip("sample data not downloaded")
    case = load_case(d / c["images"][name]["file"], d / c["cad"], d / c["mask"], d / c["json"], CFG)
    rep = inspect(case, CFG, deep=False, ps2=False)
    assert {v.part.stencil for v in rep.verdicts if v.status == "ABSENT"} == ABSENT[name]
