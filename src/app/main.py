"""FastAPI service: semantic course search over a durable BoilerVec index.

Run with ``uvicorn --factory app.main:create_app``. Only ``/api/search`` and
``/api/health`` are meant to be public; the reverse proxy keeps ``/api/upsert``
and ``/api/snapshot`` internal.
"""

import os
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.embed import Embedder, OpenAIEmbedder
from boilervec import Index, Item

DEFAULT_INDEX_DIR = "data/index"
DEFAULT_SEARCH_LIMIT = "30/minute"
MAX_UPSERT_ITEMS = 100


class CourseHit(BaseModel):
    code: str = ""
    title: str = ""
    subject: str = ""
    subject_name: str = ""
    credits: float = 0
    level: int = 0
    score: float = Field(description="Cosine similarity; 1 is a perfect match.")


class SearchResponse(BaseModel):
    query: str
    results: list[CourseHit]


class UpsertItem(BaseModel):
    key: str = Field(min_length=1, max_length=200)
    vector: list[float]
    meta: dict[str, Any] = Field(default_factory=dict)


class UpsertRequest(BaseModel):
    items: list[UpsertItem] = Field(max_length=MAX_UPSERT_ITEMS)


class UpsertResponse(BaseModel):
    inserted: int
    updated: int
    unchanged: int
    total: int


class Health(BaseModel):
    status: str
    courses: int


def create_app(
    *,
    index_dir: Path | str | None = None,
    embedder: Embedder | None = None,
    search_limit: str | None = None,
) -> FastAPI:
    index_dir = Path(
        index_dir or os.environ.get("BOILERVEC_INDEX_DIR", DEFAULT_INDEX_DIR)
    )
    search_limit = search_limit or os.environ.get(
        "BOILERVEC_SEARCH_LIMIT", DEFAULT_SEARCH_LIMIT
    )
    state: dict[str, Any] = {}
    lock = threading.Lock()  # one writer or reader at a time inside the engine

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        model = embedder or OpenAIEmbedder()
        state["embedder"] = model
        state["index"] = Index(index_dir, model.dim, "cosine")

        @lru_cache(maxsize=2048)
        def embed_query(text: str) -> NDArray[np.float32]:
            row: NDArray[np.float32] = model.embed([text])[0]
            return row

        state["embed_query"] = embed_query
        yield
        index: Index = state["index"]
        with lock:
            index.compact()
            index.close()

    def get_index() -> Index:
        index: Index = state["index"]
        return index

    limiter = Limiter(key_func=get_remote_address)
    app = FastAPI(
        title="BoilerVec",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]

    @app.get("/api/health")
    def health() -> Health:
        return Health(status="ok", courses=len(get_index()))

    @app.get("/api/search")
    @limiter.limit(search_limit)
    def search(
        request: Request,
        q: Annotated[str, Query(min_length=1, max_length=200)],
        k: Annotated[int, Query(ge=1, le=50)] = 10,
    ) -> SearchResponse:
        text = " ".join(q.split())
        if not text:
            raise HTTPException(422, "query is empty")
        embed_query: Callable[[str], NDArray[np.float32]] = state["embed_query"]
        vector = embed_query(text)
        with lock:
            hits = get_index().search(vector, k=k, ef=max(64, k))
        return SearchResponse(
            query=text,
            results=[
                CourseHit(**{**hit.meta, "score": round(1.0 - hit.distance, 4)})
                for hit in hits
            ],
        )

    @app.post("/api/upsert")
    def upsert(body: UpsertRequest) -> UpsertResponse:
        index = get_index()
        items = [Item(i.key, i.vector, i.meta) for i in body.items]
        try:
            with lock:
                result = index.upsert(items)
                total = len(index)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return UpsertResponse(
            inserted=result.inserted,
            updated=result.updated,
            unchanged=result.unchanged,
            total=total,
        )

    @app.post("/api/snapshot")
    def save_snapshot() -> dict[str, int]:
        """Snapshot the index and compact the write-ahead log."""
        index = get_index()
        with lock:
            index.compact()
            return {"last_seq": index.last_seq, "wal_bytes": index.wal_bytes}

    return app
