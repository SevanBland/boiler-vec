"""Embed Purdue courses and upsert them into a running BoilerVec API.

Usage::

    python -m app.ingest --api http://localhost:8000

Needs ``OPENAI_API_KEY``. Course data is cached in ``data/courses.json``;
pass ``--refresh`` to download it again.
"""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx

from app.courses import Course, load_or_fetch
from app.embed import Embedder, OpenAIEmbedder

BATCH = 100


def ingest(
    courses: Sequence[Course], embedder: Embedder, post: Callable[..., httpx.Response]
) -> dict[str, int]:
    """Embed ``courses`` and upsert them in batches; return summed counts."""
    totals = {"inserted": 0, "updated": 0, "unchanged": 0}
    for start in range(0, len(courses), BATCH):
        chunk = courses[start : start + BATCH]
        vectors = embedder.embed([c.text() for c in chunk])
        items = [
            {"key": c.id, "vector": v.tolist(), "meta": c.meta()}
            for c, v in zip(chunk, vectors, strict=True)
        ]
        response = post("/api/upsert", json={"items": items})
        response.raise_for_status()
        body = response.json()
        for name in totals:
            totals[name] += body[name]
        print(
            f"  {min(start + BATCH, len(courses))}/{len(courses)} courses", flush=True
        )
    post("/api/snapshot").raise_for_status()
    return totals


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--courses", type=Path, default=Path("data/courses.json"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)

    with httpx.Client() as purdue:
        courses = load_or_fetch(args.courses, purdue, refresh=args.refresh)
    print(f"Loaded {len(courses)} Spring 2027 courses")
    with httpx.Client(base_url=args.api, timeout=120) as api:
        totals = ingest(courses, OpenAIEmbedder(), api.post)
    print(
        f"Done: {totals['inserted']} inserted, {totals['updated']} updated, "
        f"{totals['unchanged']} unchanged"
    )


if __name__ == "__main__":
    main()
