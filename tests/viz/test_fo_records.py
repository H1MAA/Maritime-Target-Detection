import json

import numpy as np

from mtd.viz.fo_records import discover_finals, image_records, run_field

GT = {"images": [{"id": 1, "file_name": "seqA_00010L.jpg", "width": 2560, "height": 1440},
                 {"id": 2, "file_name": "seqA_00020L.jpg", "width": 2560, "height": 1440}],
      "annotations": [{"id": 1, "image_id": 1, "bbox": [100, 200, 20, 10], "area": 200},
                      {"id": 2, "image_id": 1, "bbox": [1000, 500, 200, 100], "area": 20000}],
      "categories": [{"id": 1, "name": "vessel"}]}
DETS = [{"image_id": 1, "bbox": [1000, 500, 200, 100], "score": 0.9},
        {"image_id": 1, "bbox": [101, 200, 20, 10], "score": 0.01},
        {"image_id": 2, "bbox": [0, 0, 50, 50], "score": 0.3},
        {"image_id": 2, "bbox": [0, 0, 50, 50], "score": 0.0005}]


def test_image_records_split_predictions_at_the_threshold_and_keep_best_scores(tmp_path):
    recs = image_records(GT, tmp_path, "mods", {"v00": (DETS, 0.25)}, low_conf=0.005, imgsz=1280)
    a, b = recs
    assert a["filepath"] == str(tmp_path / "seqA_00010L.jpg") and a["part"] == "mods"
    assert a["sequence"] == "seqA"
    g0, g1 = a["gt"]
    assert np.allclose(g0["box"], [100 / 2560, 200 / 1440, 20 / 2560, 10 / 1440])
    # native sqrt(area) 14.1 -> tiny; at the 1280 input (x0.5) 7.1 -> tiny; large one: 141 / 70.7
    assert (g0["size_native"], g0["size_1280"]) == ("tiny", "tiny")
    assert (g1["size_native"], g1["size_1280"]) == ("large", "medium")
    # best overlapping score at any confidence (IoU >= 0.5), -1 when never proposed
    assert g0["best"]["v00"] == 0.01 and g1["best"]["v00"] == 0.9
    assert [d["score"] for d in a["pred"]["v00"]] == [0.9]          # >= threshold
    assert [d["score"] for d in a["low"]["v00"]] == [0.01]           # low_conf .. threshold
    assert [d["score"] for d in b["low"]["v00"]] == [] and b["pred"]["v00"][0]["score"] == 0.3
    assert b["gt"] == [] and "sequence" in b


def test_sequence_only_for_mods(tmp_path):
    (rec, _) = image_records(GT, tmp_path, "sds", {}, low_conf=0.05, imgsz=1280)
    assert rec["sequence"] is None and rec["pred"] == {}


def test_best_is_minus_one_when_never_proposed(tmp_path):
    rec = image_records(GT, tmp_path, "mods", {"e00": ([], 0.1)}, low_conf=0.05, imgsz=1280)[0]
    assert [g["best"]["e00"] for g in rec["gt"]] == [-1.0, -1.0]


def test_discover_finals_and_field_names(tmp_path):
    for run, stem in [("e00_yolo26s_1280", "mix_final_best"), ("v00_x", "mix_final_epoch14"),
                      ("v00_x", "mix_final_epoch99"), ("smoke", "mix_final_best")]:
        d = tmp_path / run / "eval" / stem
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"threshold": 0.3}))
    (tmp_path / "h00_y" / "eval" / "mix_final_epoch14").mkdir(parents=True)  # no metrics: skipped
    found = discover_finals(tmp_path, exclude=("smoke",))
    assert [f for f, _ in found] == ["e00", "v00_epoch14", "v00_epoch99"]
    assert run_field("p00_yolo26s_p2_mix_v00", "mix_final_best", unique=True) == "p00"


def test_rule_status_marks_gt_and_detections_under_the_hull_rule():
    from mtd.viz.fo_records import rule_status

    # FiftyOne-relative [x, y, w, h]; the hull box and a same-width box 3x taller (IoU 0.33)
    hull, tall, far = [0.1, 0.5, 0.1, 0.02], [0.1, 0.46, 0.1, 0.06], [0.7, 0.1, 0.05, 0.05]
    gt_s, det_s = rule_status([hull, far], [tall], [0.9], "hull", 0.5)
    assert gt_s == ["tp", "fn"] and det_s == ["tp"]
    gt_s, det_s = rule_status([hull], [tall], [0.9], "iou", 0.5)
    assert gt_s == ["fn"] and det_s == ["fp"]
    assert rule_status([], [tall], [0.9], "hull", 0.5) == ([], ["fp"])
    assert rule_status([hull], [], [], "hull", 0.5) == (["fn"], [])
