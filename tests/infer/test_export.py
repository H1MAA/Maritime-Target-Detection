import pytest

from mtd.infer.export import engine_kwargs


def test_fp16_engine_is_dynamic_batch1_up_to_imgsz():
    kw = engine_kwargs("fp16", 1280)
    assert kw == {"format": "engine", "imgsz": 1280, "quantize": 16, "dynamic": True, "batch": 1,
                  "simplify": True, "device": 0}


def test_fp32_has_no_quantize_and_int8_needs_calibration_data():
    assert "quantize" not in engine_kwargs("fp32", 640)
    kw = engine_kwargs("int8", 1280, data="data/mix/v00/dataset.yaml", fraction=0.25)
    assert kw["quantize"] == 8 and kw["data"] == "data/mix/v00/dataset.yaml" and kw["fraction"] == 0.25
    with pytest.raises(ValueError):
        engine_kwargs("int8", 1280)
    with pytest.raises(ValueError):
        engine_kwargs("bf16", 1280)
