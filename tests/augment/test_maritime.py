import albumentations as A
import numpy as np
import pytest

from mtd.augment.maritime import Haze, build_augmentations


def _img(v=60):
    return np.full((100, 80, 3), v, np.uint8)


def test_haze_moves_pixels_toward_airlight_and_keeps_dtype():
    h = Haze(t_range=(0.5, 0.5), airlight_range=(200, 200), gradient=0.0, p=1.0)
    out = h(image=_img(60))["image"]
    assert out.dtype == np.uint8 and out.shape == (100, 80, 3)
    # I = J t + A (1 - t) = 60*0.5 + 200*0.5 = 130 (blue channel tinted up to <= 255)
    assert abs(int(out[..., 1].mean()) - 130) <= 1


def test_haze_identity_when_transmission_is_one():
    h = Haze(t_range=(1.0, 1.0), airlight_range=(220, 220), gradient=0.0, p=1.0)
    np.testing.assert_array_equal(h(image=_img(60))["image"], _img(60))


def test_haze_is_denser_at_the_top_with_a_gradient():
    h = Haze(t_range=(0.7, 0.7), airlight_range=(220, 220), gradient=0.3, p=1.0)
    out = h(image=_img(60))["image"].astype(int)
    assert out[0].mean() > out[-1].mean() + 20          # far (top) rows hazier than near rows


def test_haze_serialises_for_checkpoints():
    h = Haze(t_range=(0.6, 0.9), airlight_range=(190, 240), gradient=0.2, p=0.3)
    back = A.from_dict(A.to_dict(h))
    assert isinstance(back, Haze) and back.t_range == (0.6, 0.9) and back.p == 0.3


def test_build_augmentations_from_config():
    ts = build_augmentations([
        {"name": "Haze", "p": 0.3, "t_range": [0.6, 0.9]},
        {"name": "RandomBrightnessContrast", "p": 0.3, "brightness_limit": 0.1,
         "contrast_limit": [-0.4, 0.1]},
        {"name": "GaussianBlur", "p": 0.2, "blur_limit": [3, 5]},
    ])
    assert [type(t).__name__ for t in ts] == ["Haze", "RandomBrightnessContrast", "GaussianBlur"]
    assert ts[0].p == 0.3 and ts[1].p == 0.3
    with pytest.raises(ValueError, match="Nope"):
        build_augmentations([{"name": "Nope", "p": 1}])
