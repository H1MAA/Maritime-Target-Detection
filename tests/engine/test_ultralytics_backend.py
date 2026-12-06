from pathlib import Path

import pytest

from mtd.engine.ultralytics_backend import best_weights, model_class_name, train_kwargs

EXP = {"name": "e00", "class_agnostic": True, "model": {"framework": "ultralytics",
       "weights": "yolo26s.pt"}, "train": {"imgsz": 1280, "epochs": 3, "batch": 8}}


def test_train_kwargs_pass_through_and_add_run_fields(tmp_path):
    kw = train_kwargs(EXP, tmp_path / "dataset.yaml", tmp_path / "runs" / "e00")
    assert kw["imgsz"] == 1280 and kw["epochs"] == 3 and kw["batch"] == 8
    assert kw["data"] == str(tmp_path / "dataset.yaml")
    assert Path(kw["project"]) == tmp_path / "runs" and kw["name"] == "e00"
    assert kw["exist_ok"] is True
    assert kw["single_cls"] is True


def test_train_kwargs_multiclass_when_not_agnostic(tmp_path):
    kw = train_kwargs({**EXP, "class_agnostic": False}, tmp_path / "d.yaml", tmp_path / "r")
    assert kw["single_cls"] is False


@pytest.mark.parametrize("key", ["data", "project", "name", "single_cls"])
def test_train_kwargs_reject_fields_owned_by_the_runner(tmp_path, key):
    exp = {**EXP, "train": {**EXP["train"], key: "x"}}
    with pytest.raises(ValueError, match=key):
        train_kwargs(exp, tmp_path / "d.yaml", tmp_path / "r")


def test_model_class_name_picks_rtdetr_by_weights_name():
    assert model_class_name("yolo26s.pt") == "YOLO"
    assert model_class_name("yolo26s-p2.yaml") == "YOLO"
    assert model_class_name("rtdetr-l.pt") == "RTDETR"


def test_best_weights_location(tmp_path):
    assert best_weights(tmp_path) == tmp_path / "weights" / "best.pt"
