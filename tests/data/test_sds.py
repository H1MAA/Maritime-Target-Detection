import json

import cv2
import numpy as np
import pandas as pd
import pytest

from mtd.data.sds import prepare_sds_dataset, read_sds_metadata

CLASSES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]


def add_image(root, split, name, w, h, meta):
    d = root / "data" / "images" / split / "shard_000"
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / name), np.random.default_rng(0).integers(0, 255, (h, w, 3), np.uint8))
    with open(d / "metadata.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"file_name": name, **meta}) + "\n")


def video(source, frame, bboxes, cats):
    return {"drone": "mavic", "source": source, "frame_no": frame, "altitude_m": 30.0,
            "gimbal_pitch_deg": 90.0, "speed_mps": None,
            "objects": {"bbox": bboxes, "category": cats}}


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "SeaDronesSee"
    add_image(r, "train", "10.jpg", 64, 32, video("A.MP4", 1, [[4, 4, 10, 6]], ["swimmer"]))
    add_image(r, "train", "11.jpg", 64, 32,
              video("A.MP4", 2, [[60, 20, 10, 20], [0, 0, 5, 5]], ["boat", "buoy"]))  # 1st spills over
    add_image(r, "val", "12.jpg", 64, 32, video("B.MP4", 7, [], []))
    return r


def test_read_sds_metadata_rows(root):
    rows = read_sds_metadata(root)
    assert [r["file"] for r in rows] == ["10.jpg", "11.jpg", "12.jpg"]
    assert rows[2]["orig_split"] == "val" and rows[2]["source"] == "B.MP4"
    assert rows[1]["boxes"] == [[60, 20, 10, 20], [0, 0, 5, 5]]
    assert rows[1]["image"] == root / "data" / "images" / "train" / "shard_000" / "11.jpg"


def test_prepare_sds_writes_yolo_labels_with_real_image_size(root, tmp_path):
    out = tmp_path / "out"
    report = prepare_sds_dataset(root, out, CLASSES, workers=1)
    assert report["n_images"] == 3 and report["n_boxes"] == 3
    assert report["boxes_out_of_bounds"] == 1
    lines = (out / "labels" / "10.txt").read_text().split("\n")
    c, cx, _, _, h = lines[0].split()
    assert c == "0" and float(cx) == pytest.approx(9 / 64)  # box spans x 4..14
    assert float(h) == pytest.approx(6 / 32)
    # the spilling boat is clipped to the image: x 60..64, y 20..32
    boat = [ln for ln in (out / "labels" / "11.txt").read_text().split("\n") if ln.startswith("1 ")]
    assert float(boat[0].split()[3]) == pytest.approx(4 / 64)
    assert (out / "labels" / "12.txt").read_text() == ""
    assert (out / "images" / "11.jpg").exists()


def test_prepare_sds_images_csv_keeps_flight_metadata(root, tmp_path):
    out = tmp_path / "out"
    prepare_sds_dataset(root, out, CLASSES, workers=1)
    images = pd.read_csv(out / "images.csv", dtype={"stem": str})
    row = images.set_index("stem").loc["12"]
    assert row.orig_split == "val" and row.source == "B.MP4" and row.drone == "mavic"
    assert row.width == 64 and row.height == 32
    coco = json.loads((out / "annotations" / "all.json").read_text())
    assert [c["name"] for c in coco["categories"]] == CLASSES


def test_prepare_sds_rejects_unknown_classes(root, tmp_path):
    add_image(root, "train", "13.jpg", 64, 32, video("A.MP4", 3, [[1, 1, 2, 2]], ["kayak"]))
    with pytest.raises(KeyError, match="kayak"):
        prepare_sds_dataset(root, tmp_path / "out", CLASSES, workers=1)
