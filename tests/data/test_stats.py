import numpy as np
import pytest

from mtd.data.stats import box_table, image_intensity_stats, size_bin
from mtd.data.voc import VocObject, VocRecord


@pytest.mark.parametrize(
    ("area", "expected"),
    [(15**2, "tiny"), (16**2, "small"), (31**2, "small"), (32**2, "medium"),
     (95**2, "medium"), (96**2, "large")],
)
def test_size_bin_uses_coco_thresholds_plus_tiny(area, expected):
    assert size_bin(area) == expected


def test_box_table_has_native_and_input_scaled_sizes():
    r = VocRecord("a.jpg", 1920, 1080, [VocObject("ore carrier", 100, 200, 140, 240)])
    df = box_table([r], input_size=640)
    row = df.iloc[0]
    assert (row.w, row.h, row.area) == (40, 40, 1600)
    assert row.cx_rel == pytest.approx(120 / 1920)
    assert row.cy_rel == pytest.approx(220 / 1080)
    # 1920 -> 640 is a 1/3 scale: 40x40 (medium) becomes 13.3x13.3 (tiny)
    assert row.area_in == pytest.approx(1600 / 9)
    assert row.bin_native == "medium" and row.bin_in == "tiny"


def test_image_intensity_stats_on_flat_and_split_image():
    flat = np.full((10, 10, 3), 128, np.uint8)
    split = np.zeros((10, 10, 3), np.uint8)
    split[:, 5:] = 255
    assert image_intensity_stats(flat) == pytest.approx({"brightness": 128, "contrast": 0})
    assert image_intensity_stats(split) == pytest.approx({"brightness": 127.5, "contrast": 127.5})
