import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from boilervec import BruteForceIndex, HNSWIndex, Metric

DIM = 8

vectors = arrays(
    np.float32,
    DIM,
    elements=st.floats(-1, 1, width=32, allow_subnormal=False),
).filter(lambda candidate: float(np.linalg.norm(candidate)) > 1e-3)  # no zero vectors


def build_both(
    data: Sequence[npt.NDArray[np.float32]], metric: Metric
) -> tuple[HNSWIndex, BruteForceIndex]:
    hnsw = HNSWIndex(DIM, metric, m=4, ef_construction=32, seed=7)
    brute = BruteForceIndex(DIM, metric)
    for row in data:
        hnsw.add(row)
        brute.add(row)
    return hnsw, brute


@settings(max_examples=60, deadline=None)
@given(
    data=st.lists(vectors, min_size=1, max_size=9),
    query=vectors,
    metric=st.sampled_from(list(Metric)),
)
def test_hnsw_equals_brute_force_when_ef_covers_every_node(data, query, metric):
    # With m=4 the layer-0 link limit is 8, so no node ever has links pruned
    # and the graph stays connected. Then a beam as wide as the index visits
    # every node and must return the exact answer.
    hnsw, brute = build_both(data, metric)
    k = len(data)
    got = hnsw.search(query, k=k, ef=k)
    want = brute.search(query, k=k)
    np.testing.assert_allclose(
        [d for _, d in got], [d for _, d in want], rtol=1e-5, atol=1e-5
    )
    assert sorted(s for s, _ in got) == list(range(k))


@settings(max_examples=25, deadline=None)
@given(data=st.lists(vectors, min_size=1, max_size=60))
def test_graph_invariants_hold(data):
    hnsw, _ = build_both(data, Metric.L2)
    params = hnsw.params
    for slot, layers in enumerate(hnsw.links):
        assert len(layers) == hnsw.levels[slot] + 1
        for layer, links in enumerate(layers):
            assert len(links) <= (params.max_links_layer0 if layer == 0 else params.m)
            assert slot not in links
            assert len(set(links)) == len(links)
            assert all(hnsw.levels[neighbor] >= layer for neighbor in links)
    assert hnsw.entry_point is not None
    assert hnsw.levels[hnsw.entry_point] == hnsw.max_level == max(hnsw.levels)


def recall_at_k(
    hnsw: HNSWIndex,
    brute: BruteForceIndex,
    queries: npt.NDArray[np.float32],
    k: int,
    ef: int,
) -> float:
    hits = 0
    for q in queries:
        truth = {s for s, _ in brute.search(q, k)}
        hits += len(truth & {s for s, _ in hnsw.search(q, k, ef=ef)})
    return hits / (k * len(queries))


@pytest.mark.parametrize("metric", list(Metric))
def test_recall_on_random_data(metric):
    rng = np.random.default_rng(3)
    data = rng.standard_normal((2000, 32)).astype(np.float32)
    queries = rng.standard_normal((50, 32)).astype(np.float32)
    hnsw = HNSWIndex(32, metric, m=16, ef_construction=100, seed=1)
    brute = BruteForceIndex(32, metric)
    for row in data:
        hnsw.add(row)
        brute.add(row)
    assert recall_at_k(hnsw, brute, queries, k=10, ef=100) >= 0.95


def test_level_distribution_follows_ml():
    index = HNSWIndex(2, "l2", m=16, seed=0)
    levels = [index.level_for(slot) for slot in range(20000)]
    above_zero = sum(level > 0 for level in levels) / len(levels)
    assert above_zero == pytest.approx(1 / 16, abs=0.01)
    assert levels == [index.level_for(slot) for slot in range(20000)]
    assert math.isfinite(index.params.level_multiplier)


def test_same_inserts_build_the_same_graph():
    rng = np.random.default_rng(5)
    data = rng.standard_normal((300, 8)).astype(np.float32)
    first = HNSWIndex(8, "cosine", seed=11)
    second = HNSWIndex(8, "cosine", seed=11)
    for row in data:
        first.add(row)
        second.add(row)
    assert first.links == second.links
    assert first.entry_point == second.entry_point


def test_empty_and_invalid_inputs():
    index = HNSWIndex(3)
    assert index.search([1, 0, 0]) == []
    with pytest.raises(ValueError):
        index.search([1, 0, 0], k=0)
    with pytest.raises(ValueError):
        HNSWIndex(3, m=1)
