import numpy as np

from mtd.eval.appearance import BUCKETS, best_match_scores, bucket_shares


def test_best_match_scores_takes_highest_overlapping_detection():
    gt = np.array([[0, 0, 10, 10], [50, 50, 60, 60], [100, 100, 104, 104]], float)
    dets = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [52, 52, 70, 70], [200, 200, 210, 210]], float)
    scores = np.array([0.2, 0.6, 0.9, 0.99])
    best = best_match_scores(gt, dets, scores, iou_thr=0.5)
    # gt0: both dets overlap -> 0.6; gt1: IoU 64/388 < 0.5 -> none; gt2: none
    np.testing.assert_allclose(best, [0.6, -np.inf, -np.inf])
    loose = best_match_scores(gt, dets, scores, iou_thr=0.1)
    np.testing.assert_allclose(loose, [0.6, 0.9, -np.inf])
    assert best_match_scores(gt, np.zeros((0, 4)), np.zeros(0), 0.5).tolist() == [-np.inf] * 3


def test_bucket_shares_sum_to_one_and_use_threshold():
    best = np.array([-np.inf, -np.inf, 0.01, 0.1, 0.3, 0.5])
    shares = bucket_shares(best, threshold=0.4)
    assert list(shares) == list(BUCKETS)
    assert shares["no detection"] == 2 / 6
    assert shares["< 0.05"] == 1 / 6 and shares["0.05-0.2"] == 1 / 6
    assert shares["0.2-thr"] == 1 / 6 and shares[">= thr"] == 1 / 6
    assert abs(sum(shares.values()) - 1) < 1e-9
    assert all(v is None for v in bucket_shares(np.zeros(0), 0.4).values())


def test_bucket_shares_low_threshold_does_not_double_count():
    best = np.array([0.01, 0.06, 0.1, 0.3])
    shares = bucket_shares(best, threshold=0.064)
    assert shares["< 0.05"] == 0.25 and shares["0.05-0.2"] == 0.25 and shares["0.2-thr"] == 0
    assert shares[">= thr"] == 0.5 and abs(sum(shares.values()) - 1) < 1e-9
