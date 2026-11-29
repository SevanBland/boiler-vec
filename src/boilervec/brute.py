"""Exact nearest-neighbor search by scanning every vector."""

import numpy as np
from numpy.typing import ArrayLike

from boilervec.distance import Metric, prepare
from boilervec.store import VectorStore

Hit = tuple[int, float]


class BruteForceIndex:
    """Exact k-nearest-neighbor search, used as ground truth for HNSW.

    Each search computes the distance to every stored vector, so it is
    always correct but takes time proportional to the number of vectors.
    """

    def __init__(self, dim: int, metric: Metric | str = Metric.COSINE) -> None:
        self.metric = Metric(metric)
        self.dim = dim
        self._store = VectorStore(dim, self.metric)

    def __len__(self) -> int:
        return len(self._store)

    def add(self, vector: ArrayLike) -> int:
        """Add a vector and return its slot."""
        return self._store.append(prepare(vector, self.dim, self.metric))

    def search(self, query: ArrayLike, k: int = 10) -> list[Hit]:
        """Return up to ``k`` ``(slot, distance)`` pairs, closest first."""
        if k <= 0:
            raise ValueError("k must be positive")
        count = len(self._store)
        if count == 0:
            return []
        q = prepare(query, self.dim, self.metric)
        dists = self._store.distances_to_all(q)
        k = min(k, count)
        if k < count:
            top = np.argpartition(dists, k - 1)[:k]
        else:
            top = np.arange(count)
        order = top[np.lexsort((top, dists[top]))]
        return [(int(slot), float(dists[slot])) for slot in order]
