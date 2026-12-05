import json

import cv2
import numpy as np
import pandas as pd
import pytest

from mtd.data.prepare import prepare_voc_dataset

CLASSES = ["ore carrier", "fishing boat"]


def make_voc(root, name, w, h, objects, xml_size=None):
    (root / "JPEGImages").mkdir(parents=True, exist_ok=True)
    (root / "Annotations").mkdir(parents=True, exist_ok=True)
    img = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    cv2.imwrite(str(root / "JPEGImages" / f"{name}.jpg"), img)
    xw, xh = xml_size or (w, h)
    objs = "".join(
        f"<object><name>{c}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin>"
        f"<xmax>{x}</xmax><ymax>{y}</ymax></bndbox></object>" for c, a, b, x, y in objects)
    (root / "Annotations" / f"{name}.xml").write_text(
        f"<annotation><filename>{name}.jpg</filename><size><width>{xw}</width>"
        f"<height>{xh}</height></size>{objs}</annotation>")


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "voc"
    make_voc(root, "000001", 64, 32, [("ore carrier", 4, 4, 20, 12)])
    make_voc(root, "000002", 64, 32, [("fishing boat", 50, 20, 70, 40), ("fishing boat", 5, 5, 5, 9)])
    make_voc(root, "000003", 64, 32, [], xml_size=(100, 50))
    (root / "ImageSets" / "Main").mkdir(parents=True)
    (root / "ImageSets" / "Main" / "train.txt").write_text("000001\n")
    (root / "ImageSets" / "Main" / "test.txt").write_text("000002\n000003\n")
    return root, tmp_path / "out"


def test_prepare_writes_yolo_images_and_labels(dataset):
    root, out = dataset
    prepare_voc_dataset(root, out, CLASSES)
    assert (out / "images" / "000001.jpg").exists()
    assert (out / "labels" / "000001.txt").read_text().split()[0] == "0"
    # the out-of-bounds box is clipped, the zero-width box dropped
    assert len((out / "labels" / "000002.txt").read_text().splitlines()) == 1
    assert (out / "labels" / "000003.txt").read_text() == ""


def test_prepare_writes_coco_json(dataset):
    root, out = dataset
    prepare_voc_dataset(root, out, CLASSES)
    coco = json.loads((out / "annotations" / "all.json").read_text())
    assert len(coco["images"]) == 3 and len(coco["annotations"]) == 2


def test_prepare_writes_image_table_with_split_hash_and_intensity(dataset):
    root, out = dataset
    prepare_voc_dataset(root, out, CLASSES)
    df = pd.read_csv(out / "images.csv", dtype={"stem": str})
    assert df.set_index("stem").loc["000001", "orig_split"] == "train"
    assert df.set_index("stem").loc["000003", "orig_split"] == "test"
    assert {"phash", "brightness", "contrast", "n_objects"} <= set(df.columns)
    assert df["phash"].map(lambda s: int(s, 16)).between(0, 2**64 - 1).all()


def test_prepare_reports_label_quality_issues(dataset):
    root, out = dataset
    report = prepare_voc_dataset(root, out, CLASSES)
    assert report["n_images"] == 3
    assert report["n_boxes"] == 3
    assert report["boxes_out_of_bounds"] == 1
    assert report["boxes_degenerate"] == 1
    assert report["images_without_objects"] == ["000003"]
    assert report["xml_size_mismatch"] == ["000003"]
    assert json.loads((out / "quality_report.json").read_text()) == report
