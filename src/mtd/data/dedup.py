"""Perceptual-hash near-duplicate detection (adjacent video frames -> split leakage)."""

from __future__ import annotations

import numpy as np

_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash64(img_rgb: np.ndarray) -> int:
    """64-bit perceptual hash of an RGB image as an unsigned int."""
    import imagehash
    from PIL import Image

    bits = imagehash.phash(Image.fromarray(img_rgb)).hash.flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between two uint64 hash arrays -> (len(a), len(b))."""
    x = np.bitwise_xor(a.astype(np.uint64)[:, None], b.astype(np.uint64)[None, :])
    return _POPCOUNT8[x[..., None].view(np.uint8)].sum(axis=-1).reshape(x.shape).astype(np.int64)


def nearest_distance(queries: np.ndarray, pool: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """For each query hash, the Hamming distance to its closest hash in `pool`."""
    out = [hamming_matrix(queries[i:i + chunk], pool).min(axis=1)
           for i in range(0, len(queries), chunk)]
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)
