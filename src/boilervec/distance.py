"""Distance functions shared by every index.

Every distance follows one rule: smaller means closer. Cosine distance is
``1 - cos(a, b)`` on unit vectors, and L2 distance is the squared Euclidean
distance, which ranks neighbors the same way as the true distance without a
square root.
"""

from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

# float32 everywhere: half the memory of float64, more than enough precision to
# rank neighbors, and the type embedding APIs and ANN benchmarks use.
Vector = NDArray[np.float32]
Matrix = NDArray[np.float32]

_MIN_NORM = 1e-12


class Metric(StrEnum):
    """Supported distance metrics."""

    COSINE = "cosine"
    L2 = "l2"


def as_vector(values: ArrayLike, dim: int) -> Vector:
    """Return ``values`` as a contiguous float32 vector, checking its length."""
    vector = np.ascontiguousarray(values, dtype=np.float32)
    if vector.shape != (dim,):
        raise ValueError(f"expected a vector of shape ({dim},), got {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("vector contains NaN or infinite values")
    return vector


def normalize(vector: Vector) -> Vector:
    """Return ``vector`` scaled to unit length.

    Raises ``ValueError`` for a zero vector, which has no direction.
    """
    norm = float(np.linalg.norm(vector))
    if norm < _MIN_NORM:
        raise ValueError("cannot normalize a zero vector")
    return (vector / np.float32(norm)).astype(np.float32)


def prepare(values: ArrayLike, dim: int, metric: Metric) -> Vector:
    """Validate a vector and normalize it when the metric is cosine."""
    vector = as_vector(values, dim)
    return normalize(vector) if metric is Metric.COSINE else vector


def distances(metric: Metric, query: Vector, rows: Matrix) -> NDArray[np.float32]:
    """Return the distance from ``query`` to every row of ``rows``.

    For cosine, both ``query`` and ``rows`` must already be unit length.
    """
    if metric is Metric.COSINE:
        similarity: NDArray[np.float32] = rows @ query
        return (np.float32(1.0) - similarity).astype(np.float32)
    diff = rows - query
    return np.asarray(np.einsum("ij,ij->i", diff, diff), dtype=np.float32)


def distance(metric: Metric, a: Vector, b: Vector) -> float:
    """Return the distance between two prepared vectors."""
    if metric is Metric.COSINE:
        return float(np.float32(1.0) - np.dot(a, b))
    diff = a - b
    return float(np.dot(diff, diff))
