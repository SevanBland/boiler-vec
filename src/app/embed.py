"""Text embedders: OpenAI for real use, a deterministic fake for tests."""

import re
import zlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from openai import OpenAI

EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 512


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Return one row per text."""
        ...


class OpenAIEmbedder:
    """``text-embedding-3-small`` shortened to 512 dimensions.

    Reads ``OPENAI_API_KEY`` from the environment.
    """

    def __init__(
        self, client: OpenAI | None = None, dim: int = EMBED_DIM, batch: int = 256
    ) -> None:
        self._client = client or OpenAI()
        self.dim = dim
        self._batch = batch

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self._batch):
            chunk = list(texts[start : start + self._batch])
            response = self._client.embeddings.create(
                model=EMBED_MODEL, input=chunk, dimensions=self.dim
            )
            rows.extend(
                d.embedding for d in sorted(response.data, key=lambda d: d.index)
            )
        return np.asarray(rows, dtype=np.float32).reshape(len(texts), self.dim)


class FakeEmbedder:
    """Hashes words into buckets, so texts sharing words land close together.

    Used by tests so they never call the network.
    """

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            out[row, 0] = 0.01  # never a zero vector
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, zlib.crc32(word.encode()) % self.dim] += 1.0
        return out
