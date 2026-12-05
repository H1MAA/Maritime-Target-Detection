"""EDA metrics over the tables written by `prepare_voc_dataset`."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from mtd.data.dedup import hamming_matrix, nearest_distance
from mtd.data.stats import SIZE_BINS, size_bin


def _hashes(df: pd.DataFrame) -> np.ndarray:
    return np.array([int(h, 16) for h in df["phash"]], dtype=np.uint64)


def cross_split_nearest(images: pd.DataFrame, query: Sequence[str], pool: Sequence[str]) -> np.ndarray:
    """Hamming distance from each `query`-split image to its nearest `pool`-split image."""
    q = _hashes(images[images["orig_split"].isin(query)])
    p = _hashes(images[images["orig_split"].isin(pool)])
    return nearest_distance(q, p)


def random_pair_distances(images: pd.DataFrame, n: int = 5000, seed: int = 0) -> np.ndarray:
    """Hamming distances of `n` random distinct image pairs: the 'unrelated images' baseline."""
    h = _hashes(images)
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(h), n), rng.integers(0, len(h), n)
    keep = i != j
    x = np.bitwise_xor(h[i[keep]], h[j[keep]])
    return hamming_matrix(x, np.zeros(1, dtype=np.uint64))[:, 0]


def size_bin_shares(boxes: pd.DataFrame, scale: float = 1.0) -> pd.Series:
    """Fraction of boxes per size bin after scaling image sides by `scale`."""
    bins = (boxes["area"] * scale**2).map(size_bin)
    return bins.value_counts(normalize=True).reindex(SIZE_BINS, fill_value=0.0)
