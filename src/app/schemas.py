"""Request and response shapes for the HTTP API.

Pydantic validates every request against these before an endpoint runs, so
the endpoints never see a missing field or a 10,000-item upsert.
"""

from typing import Any

from pydantic import BaseModel, Field

MAX_UPSERT_ITEMS = 100  # matches the engine's batch size: one fsync per request


class CourseHit(BaseModel):
    # Defaults keep search working even if an older index entry lacks a field.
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


class CompactResponse(BaseModel):
    last_seq: int
    wal_bytes: int


class Health(BaseModel):
    status: str
    courses: int
    embedder: str  # lets ingest embed with the same model the server searches with
