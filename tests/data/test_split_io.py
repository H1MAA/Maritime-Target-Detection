import json

import yaml

from mtd.data.split_io import read_split_lists, write_split_files

COCO = {
    "images": [{"id": 1, "file_name": "000001.jpg"}, {"id": 2, "file_name": "000002.jpg"},
               {"id": 3, "file_name": "000003.jpg"}],
    "annotations": [{"id": 1, "image_id": 1}, {"id": 2, "image_id": 2}, {"id": 3, "image_id": 2},
                    {"id": 4, "image_id": 3}],
    "categories": [{"id": 1, "name": "ship"}],
}


def setup(tmp_path):
    processed = tmp_path / "processed"
    (processed / "annotations").mkdir(parents=True)
    (processed / "annotations" / "all.json").write_text(json.dumps(COCO))
    return processed, tmp_path / "splits"


def test_writes_stem_lists_per_split(tmp_path):
    processed, splits = setup(tmp_path)
    write_split_files(processed, splits, ["000001", "000002", "000003"], ["train", "test", "drop"], ["ship"])
    assert (splits / "train.txt").read_text().split() == ["000001"]
    assert (splits / "drop.txt").read_text().split() == ["000003"]


def test_writes_yolo_lists_and_dataset_yaml(tmp_path):
    processed, splits = setup(tmp_path)
    write_split_files(processed, splits, ["000001", "000002", "000003"], ["train", "test", "val"], ["ship"])
    assert (processed / "test.txt").read_text().split() == ["./images/000002.jpg"]
    cfg = yaml.safe_load((processed / "dataset.yaml").read_text())
    assert cfg["train"] == "train.txt" and cfg["val"] == "val.txt" and cfg["test"] == "test.txt"
    assert cfg["names"] == {0: "ship"}
    assert cfg["path"] == processed.resolve().as_posix()


def test_writes_coco_subset_per_split(tmp_path):
    processed, splits = setup(tmp_path)
    write_split_files(processed, splits, ["000001", "000002", "000003"], ["train", "test", "test"], ["ship"])
    test = json.loads((processed / "annotations" / "test.json").read_text())
    assert [im["id"] for im in test["images"]] == [2, 3]
    assert [a["id"] for a in test["annotations"]] == [2, 3, 4]
    assert test["categories"] == COCO["categories"]


def test_read_split_lists_round_trips_written_lists(tmp_path):
    processed, splits = setup(tmp_path)
    write_split_files(processed, splits, ["000003", "000001", "000002"], ["val", "train", "test"],
                      ["ship"])
    stems, split = read_split_lists(splits)
    assert dict(zip(stems, split)) == {"000001": "train", "000002": "test", "000003": "val"}


def test_read_split_lists_rejects_an_image_in_two_splits(tmp_path):
    (tmp_path / "train.txt").write_text("000001\n000002\n")
    (tmp_path / "test.txt").write_text("000002\n")
    import pytest
    with pytest.raises(ValueError, match="000002"):
        read_split_lists(tmp_path)
