import numpy as np
import pytest

from mtd.infer.predict import to_coco_results

IMAGES = [{"id": 7, "file_name": "000007.jpg"}, {"id": 9, "file_name": "000009.jpg"}]


def test_to_coco_results_maps_files_and_converts_boxes():
    preds = [("000009.jpg", np.array([[10, 20, 30, 60.0]]), np.array([0.8]), np.array([4]))]
    out = to_coco_results(preds, IMAGES, class_agnostic=True)
    assert out == [{"image_id": 9, "category_id": 1, "bbox": [10.0, 20.0, 20.0, 40.0],
                    "score": pytest.approx(0.8)}]


def test_to_coco_results_multiclass_uses_one_based_ids():
    preds = [("000007.jpg", np.array([[0, 0, 1, 1.0]]), np.array([0.5]), np.array([4]))]
    assert to_coco_results(preds, IMAGES, class_agnostic=False)[0]["category_id"] == 5


def test_to_coco_results_rejects_unknown_files():
    with pytest.raises(KeyError):
        to_coco_results([("nope.jpg", np.zeros((0, 4)), np.zeros(0), np.zeros(0))], IMAGES, True)
