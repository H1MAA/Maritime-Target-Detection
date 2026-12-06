import pytest

from mtd.engine import get_backend


def test_get_backend_by_framework():
    assert get_backend("ultralytics").__name__.endswith("ultralytics_backend")
    assert get_backend("rfdetr").__name__.endswith("rfdetr_backend")


def test_get_backend_unknown():
    with pytest.raises(ValueError, match="framework"):
        get_backend("mmdet")
