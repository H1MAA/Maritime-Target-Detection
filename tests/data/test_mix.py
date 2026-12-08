import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from mtd.data.mix import build_mix, crop_boxes, filter_yolo_lines, sds_view


@pytest.mark.parametrize("pitch, view", [
    (0.0, "horizontal"), (10.0, "horizontal"), (10.5, "low_oblique"), (30.0, "low_oblique"),
    (45.0, "high_oblique"), (60.0, "high_oblique"), (70.0, "steep"), (80.0, "nadir"),
    (90.0, "nadir"), (None, None), (float("nan"), None),
])
def test_sds_view_bins(pitch, view):
    assert sds_view(pitch) == view


def test_filter_yolo_lines_keeps_vessels_as_class0():
    lines = ["0 0.1 0.1 0.01 0.01", "1 0.5 0.5 0.2 0.1", "2 0.3 0.3 0.1 0.1", "4 0.9 0.9 0.01 0.01"]
    assert filter_yolo_lines(lines, {1, 2}) == ["0 0.5 0.5 0.2 0.1", "0 0.3 0.3 0.1 0.1"]
    assert filter_yolo_lines([""], {1}) == []


def test_crop_boxes_clips_and_drops():
    window = (100, 0, 200, 100)                       # x1, y1, x2, y2
    boxes = np.array([
        [120, 10, 140, 30],                           # fully inside -> shifted
        [180, 40, 230, 60],                           # 20 of 50 px wide inside (40%) -> dropped
        [170, 40, 220, 60],                           # 30 of 50 inside (60%) -> kept, clipped
        [300, 10, 320, 30],                           # outside
    ], float)
    out = crop_boxes(boxes, window, min_visible=0.5)
    np.testing.assert_allclose(out, [[20, 10, 40, 30], [70, 40, 100, 60]])
    assert crop_boxes(np.zeros((0, 4)), window).shape == (0, 4)


def _fixture(tmp_path):
    """Tiny processed SDS + SeaShips layout: 3 SDS train images (horizontal with a boat and a
    swimmer, oblique with only a buoy, nadir with a boat), 1 SDS val, 2 SeaShips train/val."""
    sds = tmp_path / "sds"
    (sds / "images").mkdir(parents=True)
    (sds / "labels").mkdir()
    rows = [("1", 5.0, "1 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.01 0.01\n"),
            ("2", 40.0, "4 0.5 0.5 0.01 0.01\n"),
            ("3", 90.0, "1 0.5 0.5 0.1 0.1\n"),
            ("4", 20.0, "2 0.5 0.5 0.1 0.1\n")]
    img = np.zeros((300, 400, 3), np.uint8)
    for stem, _, lab in rows:
        cv2.imwrite(str(sds / "images" / f"{stem}.jpg"), img)
        (sds / "labels" / f"{stem}.txt").write_text(lab)
    pd.DataFrame({"stem": [r[0] for r in rows], "file": [f"{r[0]}.jpg" for r in rows],
                  "width": 400, "height": 300, "gimbal_pitch_deg": [r[1] for r in rows]}
                 ).to_csv(sds / "images.csv", index=False)
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "train.txt").write_text("1\n2\n3\n")
    (splits / "val.txt").write_text("4\n")
    ss = tmp_path / "ss"
    ss.mkdir()
    (ss / "train.txt").write_text("./images/a.jpg\n")
    (ss / "val.txt").write_text("./images/b.jpg\n")
    cfg = {"name": "mix_t", "out_dir": str(tmp_path / "mix" / "t"),
           "vessel_dir": str(tmp_path / "mix" / "sds_vessel"),
           "seaships_dir": str(ss), "sds_dir": str(sds), "sds_splits": str(splits),
           "sds_vessel_ids": [1, 2], "sds_views": ["horizontal", "low_oblique", "high_oblique"],
           "sds_mode": "full", "tile": 200, "tile_overlap": 0.2, "min_visible": 0.5}
    return cfg


def test_build_mix_full_frames_keeps_background_images(tmp_path):
    cfg = _fixture(tmp_path)
    summary = build_mix(cfg)
    out = tmp_path / "mix" / "t"
    vessel = tmp_path / "mix" / "sds_vessel"
    sds_train = (out / "sds_train.txt").read_text().split()
    assert [p.rsplit("/", 1)[1] for p in sds_train] == ["1.jpg", "2.jpg"]    # nadir 3 left out
    assert (vessel / "labels" / "1.txt").read_text() == "0 0.5 0.5 0.1 0.1\n"  # swimmer dropped
    assert (vessel / "labels" / "2.txt").read_text() == ""                    # buoy -> background
    assert (vessel / "images" / "1.jpg").stat().st_nlink >= 2                 # hard link, no copy
    ds = yaml.safe_load((out / "dataset.yaml").read_text())
    assert ds["names"] == {0: "vessel"}
    assert [p.rsplit("/", 1)[1] for p in ds["train"]] == ["seaships_train.txt", "sds_train.txt"]
    assert [p.rsplit("/", 1)[1] for p in ds["val"]] == ["seaships_val.txt", "sds_val.txt"]
    assert (out / "seaships_train.txt").read_text().split() == [str(tmp_path / "ss" / "images" / "a.jpg")]
    assert summary["sds_train_images"] == 2 and summary["sds_train_vessels"] == 1


def test_build_mix_tiles_horizontal_only(tmp_path):
    cfg = {**_fixture(tmp_path), "sds_views": ["horizontal"], "sds_mode": "tiles"}
    summary = build_mix(cfg)
    out = tmp_path / "mix" / "t"
    tiles = (out / "sds_train.txt").read_text().split()
    assert len(tiles) == summary["sds_train_images"] == 6                     # 400x300, 200 px, 20%
    assert all("/tiles/images/1_" in t for t in tiles)
    labels = sorted((out / "tiles" / "labels").glob("*.txt"))
    assert len(labels) == 6
    n_boxes = sum(len(p.read_text().split("\n")) - 1 for p in labels)
    assert n_boxes == summary["sds_train_vessels"] >= 1
    for p in labels:                                                          # all inside [0,1]
        for line in p.read_text().splitlines():
            c, cx, cy, w, h = map(float, line.split())
            assert c == 0 and 0 <= cx - w / 2 and cx + w / 2 <= 1 and 0 <= cy - h / 2
