import pytest

from mtd.eval.cross import check_cross_options, eval_dir_name, parse_class_list


def test_eval_dir_name_on_the_model_own_dataset_is_the_split():
    assert eval_dir_name("val") == "val"
    assert eval_dir_name("test") == "test"


def test_eval_dir_name_cross_dataset_carries_the_gt_classes():
    assert eval_dir_name("val", "seadronessee") == "seadronessee_val"
    assert eval_dir_name("val", "seadronessee", gt_classes=["boat", "jetski"]) == \
        "seadronessee_val_gt-boat+jetski"


def test_parse_class_list():
    assert parse_class_list("boat,jetski") == ["boat", "jetski"]
    assert parse_class_list(" boat , jetski ,") == ["boat", "jetski"]


def test_cross_options_need_another_dataset():
    with pytest.raises(ValueError, match="--data"):
        check_cross_options(cross=False, gt_classes=["boat"])
    check_cross_options(cross=True, gt_classes=["boat"])
    check_cross_options(cross=False)
