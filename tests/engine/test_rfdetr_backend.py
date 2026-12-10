import json

import pytest

from mtd.engine.rfdetr_backend import (
    best_weights,
    export_roboflow,
    train_kwargs,
    variant_class_name,
)

COCO = {"images": [{"id": 1, "file_name": "000001.jpg", "width": 4, "height": 4},
                   {"id": 2, "file_name": "000002.jpg", "width": 4, "height": 4}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "bbox": [0, 0, 2, 2],
                         "area": 4, "iscrowd": 0}],
        "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}, {"id": 3, "name": "c"}]}


def make_processed(tmp_path):
    p = tmp_path / "processed"
    (p / "images").mkdir(parents=True)
    (p / "annotations").mkdir()
    for f in ("000001.jpg", "000002.jpg"):
        (p / "images" / f).write_bytes(b"jpg")
    for s in ("train", "val", "test"):
        (p / "annotations" / f"{s}.json").write_text(json.dumps(COCO))
    return p


def test_export_roboflow_writes_train_and_valid_only(tmp_path):
    out = export_roboflow(make_processed(tmp_path), tmp_path / "rf", class_agnostic=True)
    assert sorted(d.name for d in out.iterdir()) == ["train", "valid"]  # test never exposed
    ann = json.loads((out / "valid" / "_annotations.coco.json").read_text())
    assert ann["categories"] == [{"id": 1, "name": "vessel"}]
    assert {a["category_id"] for a in ann["annotations"]} == {1}
    assert (out / "train" / "000001.jpg").read_bytes() == b"jpg"


def test_export_roboflow_keeps_classes_when_not_agnostic(tmp_path):
    out = export_roboflow(make_processed(tmp_path), tmp_path / "rf", class_agnostic=False)
    ann = json.loads((out / "train" / "_annotations.coco.json").read_text())
    assert len(ann["categories"]) == 3


def test_export_roboflow_is_rerunnable(tmp_path):
    p = make_processed(tmp_path)
    export_roboflow(p, tmp_path / "rf", class_agnostic=True)
    export_roboflow(p, tmp_path / "rf", class_agnostic=True)


@pytest.mark.parametrize(("weights", "cls"), [("rfdetr-small", "RFDETRSmall"),
                                               ("rfdetr-medium", "RFDETRMedium"),
                                               ("rfdetr-nano", "RFDETRNano")])
def test_variant_class_name(weights, cls):
    assert variant_class_name(weights) == cls


def test_variant_class_name_rejects_unknown():
    with pytest.raises(ValueError):
        variant_class_name("rfdetr-huge")


def test_train_kwargs_never_run_test(tmp_path):
    exp = {"train": {"epochs": 2, "batch_size": 4, "resolution": 1280}}
    kw = train_kwargs(exp, tmp_path / "rf", tmp_path / "run")
    assert kw["dataset_dir"] == str(tmp_path / "rf") and kw["output_dir"] == str(tmp_path / "run")
    assert kw["run_test"] is False and kw["epochs"] == 2 and kw["resolution"] == 1280
    with pytest.raises(ValueError, match="run_test"):
        train_kwargs({"train": {"run_test": True}}, tmp_path / "rf", tmp_path / "run")


def test_best_weights_location(tmp_path):
    assert best_weights(tmp_path) == tmp_path / "checkpoint_best_total.pth"


def _mix(tmp_path):
    import cv2
    import numpy as np

    ss, sds, mix = tmp_path / "seaships", tmp_path / "sds_vessel", tmp_path / "mix"
    for d in (ss, sds):
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir()
    mix.mkdir()
    cv2.imwrite(str(ss / "images" / "000004.jpg"), np.zeros((100, 200, 3), np.uint8))
    (ss / "labels" / "000004.txt").write_text("3 0.5 0.5 0.2 0.4\n")          # class 3: made agnostic
    cv2.imwrite(str(sds / "images" / "4.jpg"), np.zeros((50, 80, 3), np.uint8))
    (sds / "labels" / "4.txt").write_text("")                                 # background frame
    cv2.imwrite(str(ss / "images" / "000093.jpg"), np.zeros((100, 200, 3), np.uint8))
    (ss / "labels" / "000093.txt").write_text("0 0.25 0.25 0.1 0.1\n")
    (mix / "seaships_train.txt").write_text(f"{ss / 'images' / '000004.jpg'}\n")
    (mix / "sds_train.txt").write_text(f"{sds / 'images' / '4.jpg'}\n")
    (mix / "seaships_val.txt").write_text(f"{ss / 'images' / '000093.jpg'}\n")
    (mix / "sds_val.txt").write_text("")
    return mix


def test_export_roboflow_mix_builds_train_and_valid_from_the_mix_lists(tmp_path):
    from mtd.engine.rfdetr_backend import export_roboflow_mix

    out = export_roboflow_mix(_mix(tmp_path), tmp_path / "rf")
    assert sorted(d.name for d in out.iterdir()) == ["train", "valid"]       # no test
    tr = json.loads((out / "train" / "_annotations.coco.json").read_text())
    assert [im["file_name"] for im in tr["images"]] == ["seaships_000004.jpg", "sds_4.jpg"]
    assert tr["images"][0]["width"] == 200 and tr["images"][0]["height"] == 100
    assert tr["categories"] == [{"id": 1, "name": "vessel", "supercategory": "vessel"}]
    (a,) = tr["annotations"]                                                  # background frame: none
    assert a["category_id"] == 1 and a["bbox"] == pytest.approx([80.0, 30.0, 40.0, 40.0])
    assert a["area"] == pytest.approx(1600.0) and a["iscrowd"] == 0
    assert (out / "train" / "sds_4.jpg").exists()
    va = json.loads((out / "valid" / "_annotations.coco.json").read_text())
    assert va["annotations"][0]["bbox"] == pytest.approx([40.0, 20.0, 20.0, 10.0])
    export_roboflow_mix(tmp_path / "mix", tmp_path / "rf")                    # rerunnable
