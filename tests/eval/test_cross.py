import pytest

from mtd.engine.ultralytics_backend import predict_kwargs
from mtd.eval.cross import check_cross_options, eval_dir_name, parse_class_list, with_tiling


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


def test_eval_dir_name_cross_dataset_carries_the_tiling():
    assert eval_dir_name("val", "seadronessee", tile=1280) == "seadronessee_val_tile1280"
    assert eval_dir_name("val", "seadronessee", gt_classes=["boat", "jetski"], tile=1280) == \
        "seadronessee_val_tile1280_gt-boat+jetski"


def test_tile_needs_another_dataset():
    with pytest.raises(ValueError, match="--tile"):
        check_cross_options(cross=False, tile=1280)
    check_cross_options(cross=True, gt_classes=["boat"], tile=1280)


def test_with_tiling_sets_native_tiling_in_predict_args_without_touching_the_input():
    exp = {"model": {"framework": "ultralytics"},
           "eval": {"imgsz": 1280, "predict_args": {"max_det": 500}}}
    out = with_tiling(exp, 1280)
    assert out["eval"]["predict_args"] == {"max_det": 500, "tile": 1280, "tile_overlap": 0.2}
    assert exp["eval"]["predict_args"] == {"max_det": 500}
    kw = predict_kwargs(out, imgsz=1280, conf=0.001)
    assert kw["tile"] == 1280 and kw["tile_overlap"] == 0.2


def test_with_tiling_overrides_a_configured_tiling_and_needs_no_eval_section():
    exp = {"model": {"framework": "ultralytics"},
           "eval": {"predict_args": {"tile": 640, "tile_overlap": 0.5}}}
    assert with_tiling(exp, 1280)["eval"]["predict_args"] == {"tile": 1280, "tile_overlap": 0.2}
    assert with_tiling({"model": {"framework": "ultralytics"}}, 960)["eval"]["predict_args"] == \
        {"tile": 960, "tile_overlap": 0.2}


def test_with_tiling_needs_the_ultralytics_backend():
    with pytest.raises(ValueError, match="ultralytics"):
        with_tiling({"model": {"framework": "rfdetr"}, "eval": {}}, 1280)
