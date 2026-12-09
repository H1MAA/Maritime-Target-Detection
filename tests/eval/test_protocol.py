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


def test_split_all_needs_an_external_dataset():
    with pytest.raises(PermissionError, match="--data"):
        check_split_access("all", final=False)
    with pytest.raises(PermissionError, match="--data"):
        check_split_access("all", final=True)


def test_split_all_refuses_a_dataset_with_its_own_held_out_test():
    sds = {"name": "seadronessee", "split": {"ratios": {"train": 0.7, "val": 0.15, "test": 0.15}}}
    with pytest.raises(PermissionError, match="held-out test"):
        check_split_access("all", final=False, external=sds)


def test_split_all_allowed_on_an_unsplit_external_dataset():
    check_split_access("all", final=False, external={"name": "mods"})


def test_external_dataset_does_not_unlock_test():
    with pytest.raises(PermissionError, match="--final"):
        check_split_access("test", final=False, external={"name": "mods"})


def test_mix_val_threshold_comes_from_the_combined_val_final(tmp_path):
    import json

    from mtd.eval.protocol import load_mix_val_threshold

    d = tmp_path / "mix_final_epoch49"
    d.mkdir()
    (d / "metrics.json").write_text(json.dumps(
        {"threshold": 0.27051, "threshold_source": "max F1 on SeaShips val + SDS val (vessels)"}))
    assert load_mix_val_threshold(d) == 0.27051
    (d / "metrics.json").write_text(json.dumps({"threshold": 0.3, "threshold_source": "test"}))
    with pytest.raises(ValueError):
        load_mix_val_threshold(d)
    with pytest.raises(FileNotFoundError):
        load_mix_val_threshold(tmp_path / "missing")
