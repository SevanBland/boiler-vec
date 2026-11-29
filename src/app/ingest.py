"""Embed Purdue courses and upsert them into a running BoilerVec API.

Usage::

    python -m app.ingest --api http://localhost:8000

Course data is cached in ``data/courses.json``; pass ``--refresh`` to
download it again. Upserting is safe to repeat: unchanged courses are
skipped.

Ingest goes through the HTTP API instead of opening the index directly
because only one process may hold the index, and in production that is the
running API server.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx

from app.courses import Course, load_or_fetch
from app.embed import Embedder, LocalEmbedder, OpenAIEmbedder
from app.schemas import MAX_UPSERT_ITEMS


def ingest(
    courses: Sequence[Course], embedder: Embedder, post: Callable[..., httpx.Response]
) -> dict[str, int]:
    """Embed ``courses`` and upsert them in batches; return summed counts.

    ``post`` is any function shaped like ``httpx.Client.post``, which lets
    tests pass FastAPI's in-process test client instead of a real server.
    """
    totals = {"inserted": 0, "updated": 0, "unchanged": 0}
    for start in range(0, len(courses), MAX_UPSERT_ITEMS):
        chunk = courses[start : start + MAX_UPSERT_ITEMS]
        vectors = embedder.embed([course.text() for course in chunk])
        items = [
            {"key": course.purdue_id, "vector": vector.tolist(), "meta": course.meta()}
            for course, vector in zip(chunk, vectors, strict=True)
        ]
        response = post("/api/upsert", json={"items": items})
        response.raise_for_status()
        counts = response.json()
        for name in totals:
            totals[name] += counts[name]
        done = min(start + MAX_UPSERT_ITEMS, len(courses))
        print(f"  {done}/{len(courses)} courses", flush=True)
    post("/api/snapshot").raise_for_status()
    return totals


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--courses", type=Path, default=Path("data/courses.json"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)

    with httpx.Client(base_url=args.api, timeout=120) as api:
        # Ask the server first: it fails fast if the API isn't running, and the
        # vectors must come from the same model the server searches with.
        embedder = _matching_embedder(api, args.api)
        try:
            with httpx.Client() as purdue:
                courses, source = load_or_fetch(args.courses, purdue, args.refresh)
        except httpx.HTTPError as exc:
            sys.exit(f"Could not download courses from Purdue.io ({exc}). Try again.")
        print(f"Loaded {len(courses)} Spring 2027 courses {source}")
        print(f"Embedding with the {embedder.name} model and upserting...")
        try:
            totals = ingest(courses, embedder, api.post)
        except httpx.HTTPStatusError as exc:
            sys.exit(f"The API rejected a request: {exc.response.text}")
    print(
        f"Done: {totals['inserted']} inserted, {totals['updated']} updated, "
        f"{totals['unchanged']} unchanged"
    )


def _matching_embedder(api: httpx.Client, url: str) -> Embedder:
    try:
        health = api.get("/api/health")
        health.raise_for_status()
    except httpx.HTTPError:
        sys.exit(
            f"Could not reach the BoilerVec API at {url}. Start it first:\n"
            "  uv run uvicorn --factory app.main:create_app"
        )
    name = health.json()["embedder"]
    embedders: dict[str, type[OpenAIEmbedder] | type[LocalEmbedder]] = {
        "openai": OpenAIEmbedder,
        "local": LocalEmbedder,
    }
    if name not in embedders:
        sys.exit(f"The API uses the {name!r} embedder, which ingest can't match.")
    return embedders[name]()


if __name__ == "__main__":
    main()
