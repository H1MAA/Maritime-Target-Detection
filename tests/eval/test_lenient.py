import numpy as np
import pytest

from mtd.eval.lenient import (
    ap_from_curve,
    fp_causes,
    ignored_detections,
    image_confusion,
    match_image_rule,
    pair_similarity,
)

HULL = np.array([[100, 100, 200, 120]], float)          # 100 x 20 hull box
TALL = np.array([[100, 60, 200, 120]], float)           # same width, 3x taller (cabin + mast)


def test_iou_rule_rejects_tall_box_but_low_iou_accepts_it():
    # IoU of TALL with HULL = 2000 / 6000 = 0.333
    tp, _ = match_image_rule(HULL, TALL, np.array([0.9]), rule="iou", thr=0.5)
    assert not tp[0]
    tp, gs = match_image_rule(HULL, TALL, np.array([0.9]), rule="iou", thr=0.3)
    assert tp[0] and gs[0] == pytest.approx(0.9)


def test_hull_rule_accepts_taller_box_of_same_width():
    tp, _ = match_image_rule(HULL, TALL, np.array([0.9]), rule="hull", thr=0.5)
    assert tp[0]


def test_hull_rule_rejects_box_much_wider_or_far_too_tall():
    wide = np.array([[0, 90, 400, 130]], float)          # covers the hull, but 4x wider
    giant = np.array([[100, -400, 200, 120]], float)     # same width, 26x taller
    assert pair_similarity(HULL, wide, "hull")[0, 0] == 0
    assert pair_similarity(HULL, giant, "hull")[0, 0] == 0


def test_hull_rule_rejects_box_covering_under_half_of_the_hull():
    above = np.array([[100, 40, 200, 108]], float)       # only 8 of 20 hull rows inside
    assert not match_image_rule(HULL, above, np.array([0.9]), rule="hull", thr=0.5)[0][0]


def test_matching_is_one_to_one():
    dets = np.vstack([TALL, TALL])
    tp, _ = match_image_rule(HULL, dets, np.array([0.9, 0.8]), rule="hull", thr=0.5)
    assert tp.tolist() == [True, False]


def test_ap_from_curve_perfect_and_half():
    from mtd.eval.pr import pr_curve
    assert ap_from_curve(pr_curve(np.array([0.9, 0.8]), np.array([True, True]), 2)) == pytest.approx(1.0)
    assert ap_from_curve(pr_curve(np.array([0.9]), np.array([True]), 2)) == pytest.approx(0.5)


def test_image_confusion_counts_images():
    # images: GT and det / GT no det / no GT but det / no GT no det
    out = image_confusion(n_gt=[2, 1, 0, 0], n_det=[1, 0, 3, 0])
    assert out == {"tp": 1, "fn": 1, "fp": 1, "tn": 1}


def test_fp_causes_split_localisation_other_class_and_background():
    vessels = HULL
    others = np.array([[500, 500, 520, 520]], float)     # e.g. a buoy or swimmer box
    fps = np.array([[100, 60, 200, 120],                 # overlaps the hull at IoU 0.33 -> localisation
                    [498, 498, 522, 522],                # on the buoy -> other class
                    [800, 800, 840, 840]], float)        # nothing there -> background
    assert fp_causes(fps, vessels, others) == ["localisation", "other_class", "background"]


def test_ignored_detections_match_an_ignore_box_under_the_same_rule():
    # det 0 sits on the ignore box (a float / jetski), det 1 is far away, det 2 is a vessel TP
    dets = np.array([[100, 100, 200, 120], [500, 500, 520, 520], [300, 300, 340, 320]], float)
    ignore = np.array([[100, 60, 200, 120]], float)        # IoU 0.333 with det 0
    tp = np.array([False, False, True])
    assert ignored_detections(dets, tp, ignore, "iou", 0.5).tolist() == [False, False, False]
    assert ignored_detections(dets, tp, ignore, "iou", 0.3).tolist() == [True, False, False]
    # many detections may fall on one ignore region; a TP is never ignored
    assert ignored_detections(dets[[0, 0, 2]], tp, ignore, "iou", 0.3).tolist() == [True, True, False]
    assert ignored_detections(dets, tp, np.zeros((0, 4)), "hull", 0.5).tolist() == [False] * 3
