import json

import cv2
import numpy as np
import pandas as pd
import pytest

from mtd.data.mods import prepare_mods_dataset, read_mods_frames
from mtd.eval.protocol import check_split_access
from mtd.utils.config import load_config, repo_path

CLASSES = ["ship", "person", "other"]
SEQ_A, SEQ_B = "kope100-00000010-00000030", "stru02-00000010-00000020"


def obstacle(kind, bbox):
    return {"id": 0, "type": kind, "bbox": bbox, "area": bbox[2] * bbox[3]}


def frame(name, obstacles, exhaustive=None):
    f = {"image_file_name": name, "id": 0, "all_annotations": "true", "roll": 1.0, "pitch": 2.0,
         "yaw": 3.0, "latitude": 0.0, "longitude": 0.0, "obstacles": obstacles,
         "water_edges": []}
    if exhaustive is not None:
        f["exhaustive"] = exhaustive
    return f


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "mods"
    seqs = [
        {"id": 0, "path": f"/{SEQ_A}/frames/", "exhaustive": 1, "num_frames": 2, "frames": [
            frame("00000010L.jpg", [obstacle("ship", [4, 8, 20, 10]),
                                    obstacle("negative", [20, 40, 30, 8])], exhaustive=1),
            frame("00000020L.jpg", [obstacle("other", [1, 1, 3, 3])], exhaustive=0)]},
        {"id": 1, "path": f"/{SEQ_B}/frames/", "exhaustive": 0, "num_frames": 1, "frames": [
            frame("00000010L.jpg", [obstacle("person", [10, 10, 5, 9])])]},  # same frame name
    ]
    for s in seqs:
        d = r / "sequences" / s["path"].strip("/")
        d.mkdir(parents=True)
        for f in s["frames"]:
            img = np.random.default_rng(0).integers(0, 255, (48, 64, 3), np.uint8)
            cv2.imwrite(str(d / f["image_file_name"]), img)
            cv2.imwrite(str(d / f["image_file_name"].replace("L.jpg", "R.jpg")), img)
    (r / "mods.json").write_text(json.dumps({"dataset": {"name": "modd3", "num_seq": 2,
                                                         "sequences": seqs}}))
    return r


def test_read_mods_frames_prefixes_the_sequence_and_reads_exhaustiveness(root):
    rows = read_mods_frames(root)
    assert [r["file"] for r in rows] == [f"{SEQ_A}_00000010L.jpg", f"{SEQ_A}_00000020L.jpg",
                                         f"{SEQ_B}_00000010L.jpg"]
    assert [r["exhaustive"] for r in rows] == [True, False, False]  # frame flag, then sequence
    assert rows[0]["image"] == root / "sequences" / SEQ_A / "frames" / "00000010L.jpg"
    assert rows[2]["source"] == SEQ_B and rows[2]["site"] == "stru02"
    assert rows[1]["frame_no"] == 20


def test_prepare_mods_keeps_exhaustive_frames_and_drops_negative_boxes(root, tmp_path):
    out = tmp_path / "out"
    report = prepare_mods_dataset(root, out, CLASSES, workers=1)
    assert report["n_images"] == 1 and report["n_boxes"] == 1
    assert report["boxes_negative_dropped"] == 1
    assert report["non_exhaustive_frames_dropped"] == [f"{SEQ_A}_00000020L",
                                                       f"{SEQ_B}_00000010L"]
    stem = f"{SEQ_A}_00000010L"
    c, cx, cy, w, h = (out / "labels" / f"{stem}.txt").read_text().split()
    approx = lambda v: pytest.approx(v, abs=1e-6)  # labels are written with 6 decimals
    assert c == "0" and float(cx) == approx(14 / 64) and float(cy) == approx(13 / 48)
    assert float(w) == approx(20 / 64) and float(h) == approx(10 / 48)
    assert (out / "images" / f"{stem}.jpg").exists()
    coco = json.loads((out / "annotations" / "all.json").read_text())
    assert [c["name"] for c in coco["categories"]] == CLASSES
    assert [im["file_name"] for im in coco["images"]] == [f"{stem}.jpg"]
    images = pd.read_csv(out / "images.csv", dtype={"stem": str}).set_index("stem")
    assert images.loc[stem, "source"] == SEQ_A and images.loc[stem, "site"] == "kope100"
    assert images.loc[stem, "width"] == 64 and images.loc[stem, "height"] == 48


def test_prepare_mods_can_keep_non_exhaustive_frames(root, tmp_path):
    out = tmp_path / "out"
    report = prepare_mods_dataset(root, out, CLASSES, workers=1, exhaustive_only=False)
    assert report["n_images"] == 3 and report["n_boxes"] == 3
    assert report["non_exhaustive_frames_dropped"] == []
    assert len(list((out / "images").glob("*.jpg"))) == 3  # same frame names do not collide


def test_prepare_mods_rejects_unknown_types(root, tmp_path):
    data = json.loads((root / "mods.json").read_text())
    data["dataset"]["sequences"][0]["frames"][0]["obstacles"].append(obstacle("kayak", [1, 1, 2, 2]))
    (root / "mods.json").write_text(json.dumps(data))
    with pytest.raises(KeyError, match="kayak"):
        prepare_mods_dataset(root, tmp_path / "out", CLASSES, workers=1)


def test_mods_config_is_an_unsplit_external_dataset():
    cfg = load_config(repo_path("configs/data/mods.yaml"))
    assert cfg["format"] == "mods" and cfg["classes"] == CLASSES and cfg["exhaustive_only"]
    check_split_access("all", final=False, external=cfg)  # no split of its own -> --split all
