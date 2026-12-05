import numpy as np
import pandas as pd
import pytest

from mtd.data.eda import cross_split_nearest, random_pair_distances, size_bin_shares


def images(hashes, splits):
    return pd.DataFrame({"phash": [f"{h:016x}" for h in hashes], "orig_split": splits})


def test_cross_split_nearest_measures_test_to_train_distance():
    df = images([0b0000, 0b0111, 0b0001, 0b1111], ["train", "val", "test", "test"])
    d = cross_split_nearest(df, query=["test"], pool=["train", "val"])
    assert d.tolist() == [1, 1]  # 0001 vs 0000 -> 1 ; 1111 vs 0111 -> 1


def test_random_pair_distances_excludes_self_pairs():
    df = images([0, 0, 0], ["a", "a", "a"])
    d = random_pair_distances(df, n=50, seed=0)
    assert len(d) > 0 and (d == 0).all()


def test_random_pair_distances_is_deterministic_per_seed():
    df = images(list(range(100)), ["a"] * 100)
    assert np.array_equal(random_pair_distances(df, n=30, seed=1),
                          random_pair_distances(df, n=30, seed=1))


def test_size_bin_shares_at_input_scale():
    boxes = pd.DataFrame({"area": [10.0**2, 40.0**2, 100.0**2, 200.0**2]})
    native = size_bin_shares(boxes, scale=1.0)
    assert native.to_dict() == {"tiny": 0.25, "small": 0.0, "medium": 0.25, "large": 0.5}
    third = size_bin_shares(boxes, scale=1 / 3)  # 40 -> 13.3 (tiny), 100 -> 33.3 (medium)
    assert third["tiny"] == pytest.approx(0.5)
