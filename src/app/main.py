"""FastAPI service: semantic course search over a durable BoilerVec index.

Run with ``uvicorn --factory app.main:create_app``. Only ``/api/search`` and
``/api/health`` are meant to be public; the reverse proxy keeps ``/api/upsert``
and ``/api/snapshot`` internal.
"""

import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from numpy.typing import NDArray
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.embed import Embedder, default_embedder
from app.schemas import (
    CompactResponse,
    CourseHit,
    Health,
    SearchResponse,
    UpsertRequest,
    UpsertResponse,
)
from boilervec import Index, Item

# Each embedder gets its own folder under this root (data/index/openai,
# data/index/local), because their vectors have different sizes and can't
# share one index.
DEFAULT_INDEX_ROOT = "data/index"
DEFAULT_SEARCH_LIMIT = "30/minute"
# The HNSW beam width for live searches. At 4,815 courses, 64 finds the true
# top results almost every time and still answers in about a millisecond.
SEARCH_EF = 64

log = logging.getLogger("boilervec.api")


class SearchService:
    """Owns the index and embedder, and serializes access to the index.

    FastAPI runs plain ``def`` endpoints on a thread pool, but the HNSW graph
    is not safe to read while another thread inserts into it. One lock keeps
    it correct; searches take about a millisecond, so contention is low.
    """

    def __init__(self, index: Index, embedder: Embedder) -> None:
        self.index = index
        self.embedder = embedder
        self.lock = threading.Lock()
        # Popular queries ("computer science", "psychology") repeat often, and
        # with OpenAI each embedding is a paid network call, so cache them.
        self.embed_query = lru_cache(maxsize=2048)(self._embed_query)

    def _embed_query(self, text: str) -> NDArray[np.float32]:
        vector: NDArray[np.float32] = self.embedder.embed([text])[0]
        return vector


def create_app(
    *,
    index_dir: Path | str | None = None,
    embedder: Embedder | None = None,
    search_limit: str | None = None,
) -> FastAPI:
    """Build the app. Arguments override environment settings (used by tests)."""
    index_dir = index_dir or os.environ.get("BOILERVEC_INDEX_DIR")
    search_limit = search_limit or os.environ.get(
        "BOILERVEC_SEARCH_LIMIT", DEFAULT_SEARCH_LIMIT
    )
    services: dict[str, SearchService] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        model = embedder or default_embedder()
        path = Path(index_dir) if index_dir else Path(DEFAULT_INDEX_ROOT) / model.name
        log.info("using the %s embedder and the index in %s", model.name, path)
        services["search"] = SearchService(Index(path, model.dim, "cosine"), model)
        yield
        service = services.pop("search")
        with service.lock:
            # Compacting on shutdown means the next start loads one snapshot
            # instead of replaying a long log.
            service.index.compact()
            service.index.close()

    app = FastAPI(
        title="BoilerVec",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter
    # slowapi's handler is typed for its own exception class, which FastAPI's
    # stubs don't accept; it works at runtime.
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]

    @app.get("/api/health")
    def health() -> Health:
        service = services["search"]
        return Health(
            status="ok", courses=len(service.index), embedder=service.embedder.name
        )

    @app.get("/api/search")
    @limiter.limit(search_limit)
    def search(
        request: Request,
        q: Annotated[str, Query(min_length=1, max_length=200)],
        k: Annotated[int, Query(ge=1, le=50)] = 10,
    ) -> SearchResponse:
        service = services["search"]
        text = " ".join(q.split())
        if not text:
            raise HTTPException(422, "query is empty")
        try:
            vector = service.embed_query(text)
        except Exception as exc:
            # The embedding provider is the one part outside our control. Tell
            # the visitor to retry instead of showing a 500 page.
            log.exception("embedding failed for a search")
            raise HTTPException(503, "Search is temporarily unavailable.") from exc
        with service.lock:
            hits = service.index.search(vector, k=k, ef=max(SEARCH_EF, k))
        return SearchResponse(
            query=text,
            results=[
                CourseHit(**{**hit.meta, "score": round(1.0 - hit.distance, 4)})
                for hit in hits
            ],
        )

    @app.post("/api/upsert")
    def upsert(body: UpsertRequest) -> UpsertResponse:
        service = services["search"]
        items = [Item(item.key, item.vector, item.meta) for item in body.items]
        try:
            with service.lock:
                result = service.index.upsert(items)
                total = len(service.index)
        except ValueError as exc:  # wrong dimension, NaN values, zero vector
            raise HTTPException(422, str(exc)) from exc
        return UpsertResponse(
            inserted=result.inserted,
            updated=result.updated,
            unchanged=result.unchanged,
            total=total,
        )

    @app.post("/api/snapshot")
    def save_snapshot() -> CompactResponse:
        """Snapshot the index and compact the write-ahead log."""
        service = services["search"]
        with service.lock:
            service.index.compact()
            return CompactResponse(
                last_seq=service.index.last_seq, wal_bytes=service.index.wal_bytes
            )

    return app
