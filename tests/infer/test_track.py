import numpy as np

from mtd.infer.track import ByteTrackBoxes

IMG = np.zeros((480, 640, 3), np.uint8)


def test_moving_box_keeps_one_id_and_low_scores_never_start_tracks():
    t = ByteTrackBoxes(threshold=0.5)
    ids = []
    for k in range(5):
        boxes = np.array([[100 + 2 * k, 100, 160 + 2 * k, 140], [300, 300, 340, 330]], float)
        scores = np.array([0.9, 0.3])             # second box is below the operating threshold
        b, s, i = t.update(boxes, scores, IMG)
        assert b.shape[1] == 4 and len(b) == len(s) == len(i)
        ids.append(i.tolist())
    assert ids[-1] == [ids[-1][0]] and all(x == ids[-1] for x in ids[1:])   # one stable track
    assert abs(b[0, 0] - 108) < 3                 # follows the box


def test_empty_frames_are_fine():
    t = ByteTrackBoxes(threshold=0.3)
    b, s, i = t.update(np.zeros((0, 4)), np.zeros(0), IMG)
    assert b.shape == (0, 4) and len(s) == 0 and len(i) == 0
