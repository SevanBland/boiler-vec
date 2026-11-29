import numpy as np
import pytest

from boilervec import BruteForceIndex, Metric


def test_empty_index_returns_nothing():
    assert BruteForceIndex(4).search([1, 0, 0, 0], k=3) == []


def test_search_matches_a_full_sort():
    rng = np.random.default_rng(1)
    data = rng.standard_normal((500, 16)).astype(np.float32)
    query = rng.standard_normal(16).astype(np.float32)
    index = BruteForceIndex(16, Metric.L2)
    for row in data:
        index.add(row)

    expected = np.argsort(((data - query) ** 2).sum(axis=1), kind="stable")[:10]
    got = [slot for slot, _ in index.search(query, k=10)]
    assert got == expected.tolist()


def test_cosine_search_ignores_vector_length():
    index = BruteForceIndex(2, "cosine")
    index.add([10.0, 0.0])
    index.add([0.0, 1.0])
    (best, dist), _ = index.search([1.0, 0.1], k=2)
    assert best == 0
    assert dist == pytest.approx(1 - 1 / np.sqrt(1.01), abs=1e-6)


def test_k_larger_than_index_returns_everything():
    index = BruteForceIndex(2, "l2")
    index.add([0.0, 0.0])
    index.add([1.0, 1.0])
    assert [s for s, _ in index.search([0.9, 0.9], k=50)] == [1, 0]


def test_grows_past_initial_capacity():
    index = BruteForceIndex(3, "l2")
    for i in range(3000):
        index.add([float(i), 0.0, 0.0])
    assert len(index) == 3000
    assert index.search([2999.0, 0.0, 0.0], k=1)[0][0] == 2999
