import numpy as np
import pytest

from mtd.eval.pr import (
    PRCurve,
    box_iou,
    match_image,
    metrics_at,
    pr_curve,
    recall_by_bin_at,
    select_threshold,
)


def test_box_iou_xyxy():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert box_iou(a, b) == pytest.approx(np.array([[50 / 150, 0.0]]))


def test_match_image_is_greedy_by_score_and_one_to_one():
    gt = np.array([[0, 0, 10, 10]], float)
    dets = np.array([[0, 0, 10, 10], [1, 0, 11, 10]], float)
    scores = np.array([0.6, 0.9])  # the higher-scored (slightly worse) box claims the GT
    tp, gt_score = match_image(gt, dets, scores, iou_thr=0.5)
    assert tp.tolist() == [False, True]
    assert gt_score.tolist() == [0.9]


def test_match_image_unmatched_gt_gets_minus_inf_and_no_dets_is_fine():
    gt = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float)
    tp, gt_score = match_image(gt, np.zeros((0, 4)), np.zeros(0), iou_thr=0.5)
    assert tp.shape == (0,) and np.isneginf(gt_score).all()


def test_match_image_respects_iou_threshold():
    gt = np.array([[0, 0, 10, 10]], float)
    tp, _ = match_image(gt, np.array([[6, 0, 16, 10]], float), np.array([0.9]), iou_thr=0.5)
    assert tp.tolist() == [False]


def test_pr_curve_cumulates_over_descending_scores():
    curve = pr_curve(scores=np.array([0.2, 0.9, 0.5]), tp=np.array([False, True, True]), n_gt=4)
    assert curve.thresholds.tolist() == [0.9, 0.5, 0.2]
    assert curve.precision.tolist() == pytest.approx([1.0, 1.0, 2 / 3])
    assert curve.recall.tolist() == pytest.approx([0.25, 0.5, 0.5])


def test_pr_curve_ties_are_one_operating_point():
    curve = pr_curve(np.array([0.5, 0.5, 0.9]), np.array([True, False, True]), n_gt=2)
    assert curve.thresholds.tolist() == [0.9, 0.5]
    assert curve.recall.tolist() == pytest.approx([0.5, 1.0])
    assert curve.precision.tolist() == pytest.approx([1.0, 2 / 3])


def test_select_threshold_max_f1():
    curve = PRCurve(thresholds=np.array([0.9, 0.5, 0.2]), precision=np.array([1.0, 0.9, 0.5]),
                    recall=np.array([0.2, 0.8, 0.9]))
    assert select_threshold(curve, "max_f1") == 0.5


def test_select_threshold_min_precision_takes_highest_recall_meeting_it():
    curve = PRCurve(thresholds=np.array([0.9, 0.5, 0.2]), precision=np.array([1.0, 0.9, 0.5]),
                    recall=np.array([0.2, 0.8, 0.9]))
    assert select_threshold(curve, "min_precision", min_precision=0.95) == 0.9
    assert select_threshold(curve, "min_precision", min_precision=0.9) == 0.5


def test_select_threshold_min_precision_unreachable_raises():
    curve = PRCurve(np.array([0.5]), np.array([0.4]), np.array([0.9]))
    with pytest.raises(ValueError):
        select_threshold(curve, "min_precision", min_precision=0.9)


def test_metrics_at_counts_tp_fp_fn():
    m = metrics_at(scores=np.array([0.9, 0.6, 0.3]), tp=np.array([True, False, True]), n_gt=4,
                   threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 3)
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.25)
    assert m["f1"] == pytest.approx(2 * 0.5 * 0.25 / 0.75)


def test_recall_by_bin_at_threshold():
    gt_score = np.array([0.9, 0.2, -np.inf, 0.7])
    bins = np.array(["tiny", "tiny", "small", "large"])
    r = recall_by_bin_at(gt_score, bins, threshold=0.5, order=("tiny", "small", "medium", "large"))
    assert r["tiny"] == {"n": 2, "recall": 0.5}
    assert r["small"] == {"n": 1, "recall": 0.0}
    assert r["medium"] == {"n": 0, "recall": None}
    assert r["large"] == {"n": 1, "recall": 1.0}


def test_pr_curve_without_detections_is_empty():
    curve = pr_curve(np.zeros(0), np.zeros(0, bool), n_gt=3)
    assert len(curve.thresholds) == len(curve.precision) == len(curve.recall) == 0


def test_min_recall_rule_picks_the_highest_threshold_reaching_the_recall():
    import numpy as np

    from mtd.eval.pr import PRCurve, select_threshold

    c = PRCurve(thresholds=np.array([0.9, 0.7, 0.5, 0.3, 0.1]),
                precision=np.array([1.0, 1.0, 0.9, 0.8, 0.6]),
                recall=np.array([0.2, 0.5, 0.8, 0.9, 0.95]))
    assert select_threshold(c, "min_recall", min_recall=0.85) == 0.3
    assert select_threshold(c, "min_recall", min_recall=0.8) == 0.5
    with pytest.raises(ValueError):
        select_threshold(c, "min_recall", min_recall=0.99)
