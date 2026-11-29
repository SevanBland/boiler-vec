import httpx
import pytest

from app.courses import Course, fetch, load_or_fetch, parse
from tests.app_helpers import COURSE_FIXTURE, fixture_records


def test_parse_keeps_complete_records_and_sorts_by_code():
    courses = parse(fixture_records())
    assert len(courses) == 12  # the record without a subject is skipped
    codes = [c.code for c in courses]
    assert codes == sorted(codes)
    assert codes.count("IE 59000") == 2  # topics courses share a code
    assert len({c.purdue_id for c in courses}) == 12


def test_course_fields_and_text():
    course = next(c for c in parse(fixture_records()) if c.code == "CS 25200")
    assert course.level == 200
    assert course.meta() == {
        "code": "CS 25200",
        "title": "Systems Programming",
        "subject": "CS",
        "subject_name": "Computer Sciences",
        "credits": 4.0,
        "level": 200,
    }
    assert "Systems Programming" in course.text()
    assert "Computer Sciences" in course.text()


def test_level_for_odd_numbers():
    assert Course("x", "CS", "59000", "T", "CS", 3).level == 500
    assert Course("x", "CS", "X100", "T", "CS", 3).level == 0


def test_fetch_follows_next_links_without_the_network():
    pages = {
        "first": {
            "value": [{"Id": 1}],
            "@odata.nextLink": "https://example.test/page2",
        },
        "second": {"value": [{"Id": 2}]},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "example.test":
            return httpx.Response(200, json=pages["second"])
        assert "202720" in request.url.params["$filter"]
        return httpx.Response(200, json=pages["first"])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert fetch(client) == [{"Id": 1}, {"Id": 2}]


def test_load_or_fetch_uses_the_cache(tmp_path):
    cache = tmp_path / "courses.json"
    cache.write_text(COURSE_FIXTURE.read_text())

    def fail(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not download when the cache exists")

    with httpx.Client(transport=httpx.MockTransport(fail)) as client:
        courses, source = load_or_fetch(cache, client)
    assert len(courses) == 12
    assert source.startswith("from the cache")


def unreachable(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("no network", request=request)


def test_falls_back_to_the_bundled_catalog_when_purdue_io_is_down(tmp_path):
    with httpx.Client(transport=httpx.MockTransport(unreachable)) as client:
        courses, source = load_or_fetch(tmp_path / "courses.json", client)
    assert len(courses) == 4815
    assert "bundled" in source
    assert not (tmp_path / "courses.json").exists()  # the next run retries Purdue.io


def test_refresh_reports_a_purdue_io_failure(tmp_path):
    with httpx.Client(transport=httpx.MockTransport(unreachable)) as client:
        with pytest.raises(httpx.ConnectError):
            load_or_fetch(tmp_path / "courses.json", client, refresh=True)
