import numpy as np

from mtd.eval.errors import crop_window, image_errors

V = np.array([[100, 100, 140, 120],      # found (det 0)
              [300, 300, 340, 320],      # seen only below the threshold (det 1)
              [500, 500, 540, 520]], float)  # never proposed
O = np.array([[700, 100, 710, 110]], float)  # a buoy
DETS = np.array([[100, 100, 140, 120],   # TP
                 [300, 300, 340, 320],   # below threshold
                 [699, 99, 711, 111],    # on the buoy
                 [900, 900, 950, 930],   # background
                 [100, 95, 140, 135]],   # second box on the found vessel: localisation
                float)
S = np.array([0.9, 0.1, 0.6, 0.5, 0.4])


def test_image_errors_split_fp_causes_and_fn_kinds():
    e = image_errors(V, O, ["buoy"], DETS, S, thr=0.3)
    assert e["tp"] == 1
    fps = sorted((f["cause"], f["on_class"], round(f["score"], 1)) for f in e["fp"])
    assert fps == [("background", None, 0.5), ("localisation", None, 0.4), ("other_class", "buoy", 0.6)]
    fns = sorted((f["kind"], f["best_score"]) for f in e["fn"])
    assert fns == [("below_threshold", 0.1), ("never_proposed", None)]
    assert all(len(f["box"]) == 4 for f in e["fp"] + e["fn"])


def test_image_errors_without_detections_or_gt():
    e = image_errors(V[:1], np.zeros((0, 4)), [], np.zeros((0, 4)), np.zeros(0), thr=0.3)
    assert e["tp"] == 0 and e["fp"] == [] and e["fn"][0]["kind"] == "never_proposed"
    e = image_errors(np.zeros((0, 4)), np.zeros((0, 4)), [], DETS[:1], S[:1], thr=0.3)
    assert e["fp"][0]["cause"] == "background" and e["fn"] == []


def test_crop_window_has_context_a_minimum_size_and_stays_inside_the_image():
    x1, y1, x2, y2 = crop_window([100, 100, 110, 104], 1920, 1080, scale=3.0, min_size=96)
    assert x2 - x1 >= 96 and y2 - y1 >= 96 and x1 <= 100 and x2 >= 110
    x1, y1, x2, y2 = crop_window([0, 0, 50, 30], 1920, 1080, scale=3.0, min_size=96)
    assert x1 == 0 and y1 == 0 and x2 <= 1920 and y2 <= 1080
    x1, y1, x2, y2 = crop_window([1800, 1000, 1920, 1080], 1920, 1080, scale=3.0, min_size=96)
    assert x2 == 1920 and y2 == 1080
