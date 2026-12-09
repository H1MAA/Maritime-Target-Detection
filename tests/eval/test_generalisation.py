import pytest

from mtd.eval.generalisation import gap_row, subset_gt

GT = {"images": [{"id": 1, "file_name": "a.jpg", "width": 1280, "height": 720},
                 {"id": 2, "file_name": "b.jpg", "width": 1280, "height": 720}],
      "annotations": [{"id": 1, "image_id": 1, "bbox": [10, 10, 10, 10], "area": 100, "category_id": 1, "iscrowd": 0},
                      {"id": 2, "image_id": 1, "bbox": [100, 100, 60, 60], "area": 3600, "category_id": 1, "iscrowd": 0},
                      {"id": 3, "image_id": 2, "bbox": [500, 500, 12, 12], "area": 144, "category_id": 1, "iscrowd": 0}],
      "categories": [{"id": 1, "name": "vessel"}]}


def test_subset_gt_keeps_listed_files_only():
    sub = subset_gt(GT, ["b.jpg"])
    assert [im["file_name"] for im in sub["images"]] == ["b.jpg"]
    assert [a["id"] for a in sub["annotations"]] == [3]


def test_gap_row_recall_by_size_at_fixed_thresholds_and_tiny_score():
    dets = [{"image_id": 1, "bbox": [10, 10, 10, 10], "score": 0.3, "category_id": 1},     # tiny, found at 0.25
            {"image_id": 1, "bbox": [100, 100, 60, 60], "score": 0.9, "category_id": 1},   # medium
            {"image_id": 2, "bbox": [500, 500, 12, 12], "score": 0.1, "category_id": 1}]   # tiny, below 0.25
    row = gap_row(GT, dets, thresholds={"0.25": 0.25}, imgsz=1280)
    assert row["n_tiny"] == 2 and row["R_tiny@0.25"] == 0.5 and row["R_medium@0.25"] == 1.0
    assert row["tiny_median_best"] == pytest.approx(0.2)                 # median of 0.3 and 0.1
    assert row["tiny_never"] == 0.0
    assert 0 <= row["AP50"] <= 1 and "AP_tiny" in row
