"""Search courses from the terminal through a running BoilerVec API.

Usage::

    python -m app.search "learn how computers talk over networks"
    python -m app.search "intro to philosophy" -k 3
"""

import argparse
import sys
from collections.abc import Sequence
from typing import Any

import httpx


def format_results(body: dict[str, Any]) -> str:
    """Render a search response as an aligned, numbered table."""
    results = body["results"]
    if not results:
        return f'No courses found for "{body["query"]}".'
    width = max(len(hit["code"]) for hit in results)
    lines = [f'Top {len(results)} courses for "{body["query"]}":', ""]
    for rank, hit in enumerate(results, start=1):
        credits = f"{hit['credits']:g} cr" if hit["credits"] else "var cr"
        lines.append(
            f"{rank:>3}. {hit['code']:<{width}}  {hit['score']:.2f}  "
            f"{hit['title']}  ({credits}, {hit['subject_name']})"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", help="what you want to learn, in plain words")
    parser.add_argument("-k", type=int, default=5, help="number of results (1-50)")
    parser.add_argument("--api", default="http://localhost:8000")
    args = parser.parse_args(argv)

    try:
        response = httpx.get(
            f"{args.api}/api/search", params={"q": args.query, "k": args.k}, timeout=30
        )
    except httpx.ConnectError:
        sys.exit(
            f"Could not reach the BoilerVec API at {args.api}. Start it first:\n"
            "  uv run uvicorn --factory app.main:create_app"
        )
    if response.status_code != 200:
        sys.exit(f"Search failed ({response.status_code}): {response.text}")
    print(format_results(response.json()))


if __name__ == "__main__":
    main()
