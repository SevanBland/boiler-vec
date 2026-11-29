import numpy as np
import pytest

from boilervec.distance import Metric, distance, distances, normalize, prepare


def test_cosine_distance_of_known_angles():
    x = np.array([1.0, 0.0], dtype=np.float32)
    y = np.array([0.0, 1.0], dtype=np.float32)
    assert distance(Metric.COSINE, x, x) == pytest.approx(0.0, abs=1e-6)
    assert distance(Metric.COSINE, x, y) == pytest.approx(1.0, abs=1e-6)
    assert distance(Metric.COSINE, x, -x) == pytest.approx(2.0, abs=1e-6)


def test_l2_distance_is_squared_euclidean():
    a = np.array([0.0, 0.0], dtype=np.float32)
    b = np.array([3.0, 4.0], dtype=np.float32)
    assert distance(Metric.L2, a, b) == pytest.approx(25.0)


def test_batch_distances_match_single_distances():
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((20, 8)).astype(np.float32)
    query = rng.standard_normal(8).astype(np.float32)
    for metric in Metric:
        prepped_rows = np.stack([prepare(r, 8, metric) for r in rows])
        q = prepare(query, 8, metric)
        batch = distances(metric, q, prepped_rows)
        single = [distance(metric, q, r) for r in prepped_rows]
        np.testing.assert_allclose(batch, single, rtol=1e-5, atol=1e-5)


def test_prepare_normalizes_only_for_cosine():
    v = [3.0, 4.0]
    assert np.linalg.norm(prepare(v, 2, Metric.COSINE)) == pytest.approx(1.0)
    np.testing.assert_array_equal(prepare(v, 2, Metric.L2), [3.0, 4.0])


def test_bad_vectors_are_rejected():
    with pytest.raises(ValueError, match="zero vector"):
        normalize(np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        prepare([1.0, 2.0], 3, Metric.L2)
    with pytest.raises(ValueError, match="NaN"):
        prepare([1.0, float("nan")], 2, Metric.L2)
