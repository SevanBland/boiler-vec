"""Exact nearest-neighbor search by scanning every vector."""

import numpy as np
from numpy.typing import ArrayLike

from boilervec.distance import Metric, prepare
from boilervec.store import VectorStore

Hit = tuple[int, float]  # (slot, distance), the result type every index returns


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
        dists = self._store.distances_to_all(prepare(query, self.dim, self.metric))
        k = min(k, count)
        # argpartition finds the k smallest in linear time; fully sorting
        # every distance would waste work on the thousands we throw away.
        nearest = np.argpartition(dists, k - 1)[:k] if k < count else np.arange(count)
        # Sort by distance, breaking ties by slot, so equal-distance results
        # come back in the same order as HNSW returns them. Tests compare the two.
        order = nearest[np.lexsort((nearest, dists[nearest]))]
        return [(int(slot), float(dists[slot])) for slot in order]
