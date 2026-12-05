import pytest

from mtd.data.convert import clip_box, records_to_coco, voc_to_yolo_lines
from mtd.data.voc import VocObject, VocRecord

CLASSES = ["ore carrier", "fishing boat"]


def rec(*objs, w=100, h=50, name="img.jpg"):
    return VocRecord(filename=name, width=w, height=h, objects=list(objs))


def test_clip_box_clamps_to_image():
    assert clip_box(-5, -1, 120, 60, 100, 50) == (0, 0, 100, 50)


def test_yolo_line_is_class_and_normalised_center_size():
    lines = voc_to_yolo_lines(rec(VocObject("fishing boat", 10, 10, 30, 20)), CLASSES)
    assert lines == ["1 0.200000 0.300000 0.200000 0.200000"]


def test_yolo_drops_degenerate_boxes_after_clipping():
    r = rec(VocObject("ore carrier", 100, 10, 120, 20), VocObject("ore carrier", 5, 5, 5, 9))
    assert voc_to_yolo_lines(r, CLASSES) == []


def test_yolo_unknown_class_raises():
    with pytest.raises(KeyError, match="tanker"):
        voc_to_yolo_lines(rec(VocObject("tanker", 1, 1, 2, 2)), CLASSES)


def test_coco_has_one_based_categories_and_xywh_boxes():
    coco = records_to_coco([rec(VocObject("fishing boat", 10, 10, 30, 20))], CLASSES)
    assert coco["categories"] == [
        {"id": 1, "name": "ore carrier"},
        {"id": 2, "name": "fishing boat"},
    ]
    (ann,) = coco["annotations"]
    assert ann["category_id"] == 2
    assert ann["bbox"] == [10, 10, 20, 10]
    assert ann["area"] == 200
    assert ann["iscrowd"] == 0


def test_coco_image_ids_link_annotations_to_images():
    recs = [rec(VocObject("ore carrier", 0, 0, 5, 5), name="a.jpg"),
            rec(VocObject("ore carrier", 0, 0, 5, 5), VocObject("fishing boat", 1, 1, 4, 4), name="b.jpg")]
    coco = records_to_coco(recs, CLASSES)
    ids = {im["file_name"]: im["id"] for im in coco["images"]}
    assert [a["image_id"] for a in coco["annotations"]] == [ids["a.jpg"], ids["b.jpg"], ids["b.jpg"]]
    assert len({a["id"] for a in coco["annotations"]}) == 3
