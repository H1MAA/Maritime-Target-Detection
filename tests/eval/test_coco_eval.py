import numpy as np
import pytest

from mtd.eval.coco_eval import coco_ap, evaluate_split, filter_gt_classes, to_agnostic

GT = {
    "images": [{"id": 1, "file_name": "a.jpg", "width": 1920, "height": 1080},
               {"id": 2, "file_name": "b.jpg", "width": 1920, "height": 1080}],
    "annotations": [
        {"id": 1, "image_id": 1, "category_id": 3, "bbox": [100, 100, 10, 10], "area": 100,
         "iscrowd": 0},                                                  # tiny
        {"id": 2, "image_id": 1, "category_id": 1, "bbox": [500, 500, 200, 200], "area": 40000,
         "iscrowd": 0},                                                  # large
        {"id": 3, "image_id": 2, "category_id": 2, "bbox": [0, 0, 300, 100], "area": 30000,
         "iscrowd": 0},                                                  # large
    ],
    "categories": [{"id": 1, "name": "x"}, {"id": 2, "name": "y"}, {"id": 3, "name": "z"}],
}


def det(image_id, bbox, score):
    return {"image_id": image_id, "category_id": 1, "bbox": bbox, "score": score}


PERFECT = [det(1, [100, 100, 10, 10], 0.9), det(1, [500, 500, 200, 200], 0.8),
           det(2, [0, 0, 300, 100], 0.7)]


def test_to_agnostic_maps_every_box_to_one_category():
    g = to_agnostic(GT)
    assert g["categories"] == [{"id": 1, "name": "vessel"}]
    assert {a["category_id"] for a in g["annotations"]} == {1}
    assert GT["annotations"][0]["category_id"] == 3  # input untouched


def test_coco_ap_perfect_predictions():
    m = coco_ap(to_agnostic(GT), PERFECT)
    assert m["AP"] == pytest.approx(1.0) and m["AP50"] == pytest.approx(1.0)
    assert m["AP_tiny"] == pytest.approx(1.0) and m["AP_large"] == pytest.approx(1.0)
    assert m["AP_small"] is None and m["AP_medium"] is None  # no GT in those bins


def test_coco_ap_missing_tiny_target():
    m = coco_ap(to_agnostic(GT), PERFECT[1:])
    assert m["AP_tiny"] == pytest.approx(0.0)
    assert m["AP_large"] == pytest.approx(1.0)
    assert m["AR_tiny"] == pytest.approx(0.0)


def test_evaluate_split_selects_threshold_and_reports_bins():
    dets = PERFECT[1:] + [det(2, [900, 900, 50, 50], 0.95)]  # a confident false positive
    out = evaluate_split(to_agnostic(GT), dets, iou_match=0.5, rule="max_f1")
    op = out["operating_point"]
    assert op["threshold"] == pytest.approx(0.7)
    assert (op["tp"], op["fp"], op["fn"]) == (2, 1, 1)
    assert out["recall_by_size"]["tiny"] == {"n": 1, "recall": 0.0}
    assert out["recall_by_size"]["large"] == {"n": 2, "recall": 1.0}
    assert out["coco"]["AP_large"] is not None
    assert len(out["curve"].thresholds) == 3


def test_evaluate_split_uses_a_given_threshold_without_selecting():
    out = evaluate_split(to_agnostic(GT), PERFECT, iou_match=0.5, threshold=0.85)
    assert out["operating_point"]["threshold"] == 0.85
    assert out["operating_point"]["tp"] == 1


def test_evaluate_split_handles_no_detections():
    out = evaluate_split(to_agnostic(GT), [], iou_match=0.5, threshold=0.5)
    assert out["operating_point"]["recall"] == 0.0
    assert np.isnan(out["coco"]["AP"]) or out["coco"]["AP"] in (0.0, None)


def test_filter_gt_classes_keeps_named_boxes_and_every_image():
    g = filter_gt_classes(GT, ["x", "y"])
    assert [a["id"] for a in g["annotations"]] == [2, 3]
    assert [im["id"] for im in g["images"]] == [1, 2]
    assert [c["name"] for c in g["categories"]] == ["x", "y"]
    assert len(GT["annotations"]) == 3 and len(GT["categories"]) == 3  # input untouched


def test_filter_gt_classes_false_alarms_on_images_left_without_gt_still_count():
    g = to_agnostic(filter_gt_classes(GT, ["y"]))  # image 1 keeps no box
    out = evaluate_split(g, PERFECT, iou_match=0.5, threshold=0.5)
    op = out["operating_point"]
    assert out["n_images"] == 2 and out["n_gt"] == 1
    assert (op["tp"], op["fp"], op["fn"]) == (1, 2, 0)
    assert out["coco"]["AP50"] == pytest.approx(1 / 3, abs=1e-3)  # both FPs outscore the TP


def test_filter_gt_classes_rejects_unknown_names():
    with pytest.raises(KeyError, match="ship"):
        filter_gt_classes(GT, ["x", "ship"])
