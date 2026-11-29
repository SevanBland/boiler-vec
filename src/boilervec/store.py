"""A growable, contiguous float32 matrix that hands out integer slots."""

import numpy as np
from numpy.typing import NDArray

from boilervec.distance import Matrix, Metric, Vector, distances

_INITIAL_CAPACITY = 1024


class VectorStore:
    """Rows of a float32 matrix, addressed by slot number (0, 1, 2, ...).

    Capacity doubles when full, so appending is cheap on average and every
    vector stays in one contiguous block that NumPy can scan quickly.
    """

    def __init__(self, dim: int, metric: Metric) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.metric = metric
        self._data: Matrix = np.empty((_INITIAL_CAPACITY, dim), dtype=np.float32)
        self._count = 0

    def __len__(self) -> int:
        return self._count

    @property
    def vectors(self) -> Matrix:
        """A read-only view of every stored vector, one row per slot."""
        view = self._data[: self._count]
        view.flags.writeable = False
        return view

    def append(self, vector: Vector) -> int:
        """Store a prepared vector and return its slot."""
        if self._count == len(self._data):
            grown = np.empty((len(self._data) * 2, self.dim), dtype=np.float32)
            grown[: self._count] = self._data[: self._count]
            self._data = grown
        slot = self._count
        self._data[slot] = vector
        self._count += 1
        return slot

    def load(self, vectors: Matrix) -> None:
        """Replace the contents with ``vectors`` (used when restoring a snapshot)."""
        capacity = max(_INITIAL_CAPACITY, len(vectors))
        self._data = np.empty((capacity, self.dim), dtype=np.float32)
        self._data[: len(vectors)] = vectors
        self._count = len(vectors)

    def get(self, slot: int) -> Vector:
        if not 0 <= slot < self._count:
            raise IndexError(f"slot {slot} out of range")
        row: Vector = self._data[slot]
        return row

    def distances_to(
        self, query: Vector, slots: NDArray[np.intp] | list[int]
    ) -> NDArray[np.float32]:
        """Distances from ``query`` to the given slots, in the same order."""
        return distances(self.metric, query, self._data[slots])

    def distances_to_all(self, query: Vector) -> NDArray[np.float32]:
        return distances(self.metric, query, self._data[: self._count])
