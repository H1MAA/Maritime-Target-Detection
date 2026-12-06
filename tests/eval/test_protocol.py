import json

import pytest

from mtd.eval.protocol import check_split_access, load_val_threshold, save_val_threshold


def test_val_is_always_allowed():
    check_split_access("val", final=False)


def test_test_split_needs_the_final_flag():
    with pytest.raises(PermissionError, match="--final"):
        check_split_access("test", final=False)
    check_split_access("test", final=True)


def test_unknown_split_rejected():
    with pytest.raises(ValueError):
        check_split_access("train", final=True)


def test_threshold_round_trip(tmp_path):
    save_val_threshold(tmp_path, 0.42, rule="max_f1", min_precision=None)
    assert load_val_threshold(tmp_path) == 0.42
    assert json.loads((tmp_path / "eval" / "val" / "threshold.json").read_text())["rule"] == "max_f1"


def test_missing_val_threshold_blocks_test(tmp_path):
    with pytest.raises(FileNotFoundError, match="val"):
        load_val_threshold(tmp_path)
