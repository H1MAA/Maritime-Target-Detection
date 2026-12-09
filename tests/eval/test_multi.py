import os
import time

from mtd.eval.coco_eval import evaluate_split
from mtd.eval.multi import merge_parts, ready_checkpoints, subsample_mods, to_input_scale


def _gt(images, anns):
    return {"images": images, "categories": [{"id": 1, "name": "vessel"}],
            "annotations": [{"id": i + 1, "image_id": im, "category_id": 1, "bbox": b,
                             "area": b[2] * b[3], "iscrowd": 0} for i, (im, b) in enumerate(anns)]}


def test_subsample_mods_every4_per_sequence():
    names = [f"seqA_{n:08d}L.jpg" for n in (10, 20, 30, 40, 50)] + \
            [f"seqB_{n:08d}L.jpg" for n in (5, 15)]
    images = [{"id": i + 1, "file_name": f, "width": 10, "height": 10} for i, f in enumerate(names)]
    gt = _gt(images, [(1, [0, 0, 2, 2]), (2, [0, 0, 2, 2]), (5, [0, 0, 2, 2]), (6, [1, 1, 2, 2])])
    sub = subsample_mods(gt, every=4)
    assert [im["file_name"] for im in sub["images"]] == [names[0], names[4], names[5]]
    assert sorted(a["image_id"] for a in sub["annotations"]) == [1, 5, 6]


def test_to_input_scale_moves_bins_but_keeps_iou():
    images = [{"id": 1, "file_name": "a.jpg", "width": 3840, "height": 2160}]
    gt = _gt(images, [(1, [100, 100, 60, 60])])            # native 60 px (medium)
    dets = [{"image_id": 1, "category_id": 1, "bbox": [102, 101, 60, 58], "score": 0.9}]
    g2, d2 = to_input_scale(gt, dets, 1280)                # / 3 -> 20 px (small)
    assert g2["annotations"][0]["area"] == 400.0
    assert d2[0]["bbox"] == [34.0, 101 / 3, 20.0, 58 / 3]
    assert gt["annotations"][0]["area"] == 3600            # input not modified
    r1 = evaluate_split(gt, dets, threshold=0.5)
    r2 = evaluate_split(g2, d2, threshold=0.5)
    assert r1["operating_point"]["tp"] == r2["operating_point"]["tp"] == 1
    assert r1["recall_by_size"]["medium"]["n"] == 1 and r2["recall_by_size"]["small"]["n"] == 1


def test_merge_parts_renumbers_ids_and_tracks_owner():
    a = _gt([{"id": 1, "file_name": "x.jpg", "width": 9, "height": 9}], [(1, [0, 0, 2, 2])])
    b = _gt([{"id": 1, "file_name": "x.jpg", "width": 9, "height": 9}], [(1, [1, 1, 2, 2])])
    da = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 2, 2], "score": 0.8}]
    db = [{"image_id": 1, "category_id": 1, "bbox": [1, 1, 2, 2], "score": 0.7}]
    gt, dets, owner = merge_parts({"seaships": (a, da), "sds": (b, db)})
    ids = [im["id"] for im in gt["images"]]
    assert len(set(ids)) == 2 and len({x["id"] for x in gt["annotations"]}) == 2
    assert owner == {ids[0]: "seaships", ids[1]: "sds"}
    assert sorted(d["image_id"] for d in dets) == sorted(ids)
    assert evaluate_split(gt, dets, threshold=0.5)["operating_point"]["tp"] == 2


def test_ready_checkpoints_skips_fresh_file_while_training(tmp_path):
    for e in (0, 1, 2):
        (tmp_path / f"epoch{e}.pt").write_bytes(b"x")
    old = time.time() - 120
    for e in (0, 1):
        os.utime(tmp_path / f"epoch{e}.pt", (old, old))
    assert [e for e, _ in ready_checkpoints(tmp_path, done=set(), training=True)] == [0, 1]
    assert [e for e, _ in ready_checkpoints(tmp_path, done={0}, training=True)] == [1]
    assert [e for e, _ in ready_checkpoints(tmp_path, done={0}, training=False)] == [1, 2]
    assert ready_checkpoints(tmp_path / "missing", done=set(), training=True) == []


def test_part_gt_file_by_split():
    import pytest

    from mtd.eval.multi import part_gt_file

    assert part_gt_file("seaships", "val") == "val.json"
    assert part_gt_file("sds", "test") == "test.json"
    assert part_gt_file("mods", "val") == "all.json"     # MODS is scored whole, never split
    with pytest.raises(ValueError):
        part_gt_file("mods", "test")
    with pytest.raises(ValueError):
        part_gt_file("seaships", "train")
