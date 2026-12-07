import numpy as np
import pandas as pd
import pytest

from mtd.data.split import (
    assign_blocks,
    balance_labels,
    group_split,
    key_groups,
    max_same_class_iou,
    min_cross_split_time_gap,
    recording_groups,
    temporal_links,
)


def fixed_blocks(n, size):
    return np.arange(n) // size

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


# --- continuity links -------------------------------------------------------------------------

def test_max_same_class_iou_ignores_other_classes():
    a = [("ship", (0, 0, 10, 10)), ("boat", (50, 50, 60, 60))]
    b = [("boat", (0, 0, 10, 10)), ("ship", (5, 0, 15, 10))]
    assert max_same_class_iou(a, b) == pytest.approx(50 / 150)


def test_max_same_class_iou_empty_is_zero():
    assert max_same_class_iou([], [("ship", (0, 0, 1, 1))]) == 0.0


def test_temporal_links_by_box_overlap_or_similar_background():
    boxes = [[("s", (0, 0, 10, 10))], [("s", (1, 0, 11, 10))], [("s", (80, 80, 90, 90))],
             [("s", (200, 200, 210, 210))]]
    hashes = np.array([0, 0b1111_1111, 0b1111_1111, 0], dtype=np.uint64)
    links = temporal_links(boxes, hashes, max_gap=1, iou_thr=0.3, hash_thr=2)
    # 0-1: box overlap ; 1-2: identical background ; 2-3: neither
    assert sorted(links) == [(0, 1), (1, 2)]


def test_temporal_links_reach_up_to_max_gap():
    boxes = [[("s", (0, 0, 10, 10))], [], [("s", (0, 0, 10, 10))]]
    hashes = np.array([0, 2**40 - 1, 2**20 - 1], dtype=np.uint64)
    assert temporal_links(boxes, hashes, max_gap=1, iou_thr=0.3, hash_thr=0) == []
    assert temporal_links(boxes, hashes, max_gap=2, iou_thr=0.3, hash_thr=0) == [(0, 2)]


# --- assignment ---------------------------------------------------------------------------------

def test_assign_blocks_hits_target_ratios_by_image_count():
    blocks = fixed_blocks(1000, 10)
    labels = np.array(["a", "b"] * 500)
    split = assign_blocks(blocks, labels, RATIOS, trials=500, seed=0)[blocks]
    shares = pd.Series(split).value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.7, abs=0.02)
    assert shares["test"] == pytest.approx(0.15, abs=0.02)


def test_assign_blocks_balances_classes():
    # first half of the sequence is all "a", second half all "b": each split must still get both
    blocks = fixed_blocks(1000, 20)
    labels = np.array(["a"] * 500 + ["b"] * 500)
    split = assign_blocks(blocks, labels, RATIOS, 500, 0)[blocks]
    for s in RATIOS:
        assert set(labels[split == s]) == {"a", "b"}


def test_assign_blocks_spreads_a_rare_class_over_every_split():
    # 50 blocks of 20; the rare class "r" fills only 4 blocks (~4% of images), spread over time
    blocks = fixed_blocks(1000, 20)
    labels = np.array(["a", "b"] * 500, dtype=object)
    for blk in (3, 17, 29, 41):
        labels[blocks == blk] = "r"
    split = assign_blocks(blocks, labels.astype(str), RATIOS, 2000, 0)[blocks]
    for s in RATIOS:
        assert "r" in set(labels[split == s]), s


def test_assign_blocks_balances_instances_from_multi_label_images():
    # images carry several box classes; "r" only appears as a secondary box in 4 blocks
    blocks = fixed_blocks(1000, 20)
    labels = [["a"] if i % 2 else ["b"] for i in range(1000)]
    for i in np.flatnonzero(np.isin(blocks, (3, 17, 29, 41))):
        labels[i] = labels[i] + ["r"]
    split = assign_blocks(blocks, labels, RATIOS, 2000, 0)[blocks]
    for s in RATIOS:
        assert any("r" in labels[i] for i in np.flatnonzero(split == s)), s


def test_assign_blocks_is_deterministic_per_seed():
    blocks, labels = fixed_blocks(300, 10), np.array(["a", "b", "c"] * 100)
    assert (assign_blocks(blocks, labels, RATIOS, 50, 3) == assign_blocks(blocks, labels, RATIOS, 50, 3)).all()


# --- recording groups ----------------------------------------------------------------------------

def test_recording_groups_join_same_camera_frames_close_in_time():
    cams = ["211", "211", "211", "005", "211"]
    secs = [100, 104, 900, 102, None]
    g = recording_groups(cams, secs, max_dt=60, links=[])
    assert g[0] == g[1]                      # 4 s apart, same camera
    assert g[2] != g[0]                      # 13 min later
    assert g[3] != g[0]                      # same time, other camera
    assert len(set(g)) == 4                  # the frame without a time is its own group


def test_recording_groups_ignore_id_order():
    # frames of one moment stored far apart in id order are still one recording
    g = recording_groups(["011"] * 4, [10, 5000, 12, 5003], max_dt=60, links=[])
    assert g[0] == g[2] and g[1] == g[3] and g[0] != g[1]


def test_recording_groups_chain_within_max_dt():
    g = recording_groups(["a"] * 3, [0, 50, 100], max_dt=60, links=[])
    assert len(set(g)) == 1


def test_recording_groups_add_continuity_links_for_frames_without_time():
    g = recording_groups(["a", "a", "a"], [0, None, 999], max_dt=60, links=[(0, 1)])
    assert g[0] == g[1] != g[2]


def test_recording_groups_links_never_merge_two_timed_recordings():
    # a fixed camera's background looks alike every day: a link must not override the timestamps
    g = recording_groups(["a"] * 4, [0, 10, 5000, 5010], max_dt=60, links=[(1, 2)])
    assert g[0] == g[1] and g[2] == g[3] and g[1] != g[2]


def test_recording_groups_links_merge_timed_frames_whose_camera_was_misread():
    # same moment, ship box carries over, but OCR read the camera as "214" on a run of frames
    g = recording_groups(["211", "211", "214", "214"], [0, 2, 4, 6], max_dt=60, links=[(1, 2)])
    assert len(set(g)) == 1


def test_recording_groups_time_agreement_beats_link_votes_for_unread_camera():
    # frame 2: camera unread, time read; it agrees in time with 0-1 but has more links to 3-4
    g = recording_groups(["a", "a", None, "a", "a"], [0, 10, 12, 5000, 5010], max_dt=60,
                         links=[(1, 2), (2, 3), (2, 4)])
    assert g[2] == g[0] and g[3] != g[0]


def test_recording_groups_untimed_frame_joins_only_its_best_linked_recording():
    # frame 2 has no time and links to both recordings: it must not bridge them
    g = recording_groups(["a"] * 5, [0, 10, None, 5000, 5010], max_dt=60,
                         links=[(0, 2), (1, 2), (2, 3)])
    assert g[2] == g[0] and g[3] != g[0]


def test_recording_groups_untimed_frames_attach_as_one_component():
    # 2-3 have no time and are linked to each other; only 3 is linked to the recording 0-1
    g = recording_groups(["a"] * 4, [0, 10, None, None], max_dt=60, links=[(2, 3), (3, 1)])
    assert len(set(g)) == 1


# --- end to end -----------------------------------------------------------------------------------

def test_group_split_keeps_every_group_in_one_split():
    groups = np.repeat(np.arange(40), 25)
    labels = ["a", "b"] * 500
    split = group_split(groups, labels, RATIOS, trials=200, seed=0)
    assert pd.Series(split).groupby(groups).nunique().max() == 1
    assert set(split) == {"train", "val", "test"}


def test_min_cross_split_time_gap_per_camera():
    cams = ["a", "a", "a", "b", "b"]
    secs = [0, 100, 300, 105, 5000]
    split = ["train", "test", "val", "train", "test"]
    # a: test@100 vs train@0 -> 100, vs val@300 -> 200 ; b: 4895 ; camera b@105 vs a@100 ignored
    assert min_cross_split_time_gap(cams, secs, split) == 100


# --- grouping by a metadata key (SeaDronesSee: source video) -----------------------------------

def test_key_groups_one_id_per_distinct_key():
    g = key_groups(["b.mp4", "a.mp4", "b.mp4", "rgb"])
    assert g[0] == g[2] and len(set(g)) == 3


def test_key_groups_rejects_missing_keys():
    with pytest.raises(ValueError, match="1"):
        key_groups(["a.mp4", None])


def test_balance_labels_adds_size_tokens():
    labels = balance_labels([["boat", "swimmer"], []], [["small", "tiny"], []], balance_sizes=True)
    assert labels == [["boat", "swimmer", "size:small", "size:tiny"], []]
    assert balance_labels([["boat"]], [["small"]], balance_sizes=False) == [["boat"]]
