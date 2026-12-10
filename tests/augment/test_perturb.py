import numpy as np
import pytest

from mtd.augment.perturb import CONDITIONS, perturb


def _img(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((120, 160, 3), 90, np.uint8)
    img[40:60, 50:90] = 230                                    # a bright "hull"
    return np.clip(img + rng.integers(-10, 10, img.shape), 0, 255).astype(np.uint8)


def _sharp(img):
    g = img.astype(float).mean(2)
    return np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()


def test_clean_is_identity_and_every_condition_keeps_shape_and_dtype():
    img = _img()
    assert np.array_equal(perturb(img, "clean", seed=1), img)
    for name in CONDITIONS:
        out = perturb(img, name, seed=1)
        assert out.shape == img.shape and out.dtype == np.uint8, name
        assert np.array_equal(out, perturb(img, name, seed=1)), name   # deterministic per seed


def test_each_condition_does_what_it_says():
    img = _img()
    std = img.astype(float).std()
    assert perturb(img, "haze_strong", seed=0).astype(float).std() < perturb(img, "haze_mild", seed=0).astype(float).std() < std
    assert _sharp(perturb(img, "blur_strong", seed=0)) < _sharp(perturb(img, "blur_mild", seed=0)) < _sharp(img)
    assert perturb(img, "noise_strong", seed=0).astype(float).std() > std
    assert perturb(img, "overexposed", seed=0).mean() > img.mean()
    assert perturb(img, "low_light", seed=0).mean() < img.mean()
    assert not np.array_equal(perturb(img, "jpeg_q20", seed=0), img)


def test_unknown_condition_rejected():
    with pytest.raises(KeyError):
        perturb(_img(), "rain", seed=0)
