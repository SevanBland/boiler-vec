"""Text embedders: OpenAI in production, a local model without a key, a fake for tests.

The live site uses OpenAI. Anyone who clones the repository without an
OpenAI key still gets real semantic search from a small model that runs on
the CPU, so the project works for a grader with no account and no cost.
"""

import os
import re
import zlib
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from openai import OpenAI

OPENAI_MODEL = "text-embedding-3-small"
# The model can return shortened vectors. 512 of its 1,536 dimensions cuts
# index memory and snapshot size by two thirds, and short course titles don't
# need the extra detail.
OPENAI_DIM = 512

# A static embedding model: each word maps to a stored vector and a text's
# vector is their weighted average. That is less accurate than a transformer
# like OpenAI's, but it is a 30 MB download and embeds the whole catalog in
# well under a second on a laptop CPU.
LOCAL_MODEL = "minishlab/potion-base-8M"
LOCAL_DIM = 256


class Embedder(Protocol):
    """Anything that turns texts into vectors of a fixed length."""

    name: str  # identifies the vector space; indexes are stored per name
    dim: int

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Return one row per text."""
        ...


class OpenAIEmbedder:
    """``text-embedding-3-small`` shortened to 512 dimensions.

    Reads ``OPENAI_API_KEY`` from the environment.
    """

    name = "openai"

    def __init__(
        self, client: OpenAI | None = None, dim: int = OPENAI_DIM, batch: int = 256
    ) -> None:
        # 256 texts per request keeps each request well under the API's size
        # limits while making only about 20 calls for the whole catalog.
        self._client = client or OpenAI()
        self.dim = dim
        self._batch = batch

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self._batch):
            chunk = list(texts[start : start + self._batch])
            response = self._client.embeddings.create(
                model=OPENAI_MODEL, input=chunk, dimensions=self.dim
            )
            # Each result carries the index of its input text; sort by it
            # rather than relying on the order of the response.
            ordered = sorted(response.data, key=lambda item: item.index)
            rows.extend(item.embedding for item in ordered)
        return np.asarray(rows, dtype=np.float32).reshape(len(texts), self.dim)


class LocalEmbedder:
    """A small open-source model that needs no API key or network after setup.

    The model is downloaded from Hugging Face on first use and cached.
    """

    name = "local"
    dim = LOCAL_DIM

    def __init__(self) -> None:
        # Loaded lazily, so choosing this embedder (or testing that choice)
        # doesn't trigger a download until text actually needs embedding.
        self._model: Any = None

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if self._model is None:
            # The model is public, so no Hugging Face token is needed. Without
            # this, the first download prints an "unauthenticated requests"
            # notice that looks like an error. Must be set before the import.
            os.environ.setdefault("HF_HUB_VERBOSITY", "error")
            from model2vec import StaticModel  # heavy import, only when needed

            self._model = StaticModel.from_pretrained(LOCAL_MODEL)
        vectors = self._model.encode(list(texts))
        return np.asarray(vectors, dtype=np.float32).reshape(len(texts), self.dim)


class FakeEmbedder:
    """Hashes words into buckets, so texts sharing words land close together.

    Used by tests so they never call the network or download a model.
    """

    name = "fake"

    def __init__(self, dim: int = OPENAI_DIM) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            out[row, 0] = 0.01  # never a zero vector
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, zlib.crc32(word.encode()) % self.dim] += 1.0
        return out


def default_embedder() -> Embedder:
    """OpenAI when a key is configured, otherwise the local model.

    Set ``BOILERVEC_EMBEDDER`` to ``openai`` or ``local`` to choose explicitly.
    """
    choice = os.environ.get("BOILERVEC_EMBEDDER", "").lower()
    if choice not in ("", "openai", "local"):
        raise ValueError(
            f"BOILERVEC_EMBEDDER must be 'openai' or 'local', not {choice!r}"
        )
    if choice == "openai" or (choice == "" and os.environ.get("OPENAI_API_KEY")):
        return OpenAIEmbedder()
    return LocalEmbedder()
