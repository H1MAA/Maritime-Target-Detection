import numpy as np

from mtd.data.dedup import hamming_matrix, nearest_distance


def test_hamming_matrix_counts_differing_bits():
    a = np.array([0b0000, 0b1111], dtype=np.uint64)
    b = np.array([0b0001, 0b1111, 0], dtype=np.uint64)
    assert hamming_matrix(a, b).tolist() == [[1, 4, 0], [3, 0, 4]]


def test_hamming_matrix_handles_high_bit():
    a = np.array([1 << 63], dtype=np.uint64)
    b = np.array([0], dtype=np.uint64)
    assert hamming_matrix(a, b).tolist() == [[1]]


def test_nearest_distance_per_query():
    queries = np.array([0b0011, 0b1000], dtype=np.uint64)
    pool = np.array([0b0001, 0b1111], dtype=np.uint64)
    # 0b0011 vs 0b0001 -> 1 ; 0b1000 vs 0b0001 -> 2, vs 0b1111 -> 3
    assert nearest_distance(queries, pool).tolist() == [1, 2]
