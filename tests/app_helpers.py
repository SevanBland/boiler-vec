"""Helpers shared by the API and course-data tests."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from app.courses import Course, parse

# A dozen real Purdue.io records (plus one broken one), so tests never touch
# the network and always see the same data.
COURSE_FIXTURE = Path(__file__).parent / "app" / "fixtures" / "purdue_courses.json"


def fixture_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = json.loads(COURSE_FIXTURE.read_text())
    return records


def fixture_courses() -> list[Course]:
    return parse(fixture_records())


def post_via(client: Any) -> Callable[..., httpx.Response]:
    """Adapt FastAPI's test client to the ``post`` function ``ingest`` expects.

    The test client is an ``httpx.Client`` at runtime, but its type stubs
    don't say so, so mypy needs this one explicit annotation.
    """
    post: Callable[..., httpx.Response] = client.post
    return post
