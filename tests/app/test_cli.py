"""The two command-line tools: friendly errors and readable output."""

import pytest

from app import ingest, search

CLOSED_PORT = "http://127.0.0.1:9"  # nothing listens here, so connecting fails


def test_search_output_is_a_ranked_table():
    body = {
        "query": "networks",
        "results": [
            {
                "code": "CS 42200",
                "title": "Computer Networks",
                "score": 0.42,
                "credits": 3.0,
                "subject_name": "Computer Sciences",
            },
            {
                "code": "ECE 54700",
                "title": "Intro To Networks",
                "score": 0.4,
                "credits": 0,
                "subject_name": "Elec & Comp Engr",
            },
        ],
    }
    lines = search.format_results(body).splitlines()
    assert lines[0] == 'Top 2 courses for "networks":'
    assert lines[2].startswith("  1. CS 42200 ")
    assert "0.42  Computer Networks  (3 cr, Computer Sciences)" in lines[2]
    assert "(var cr, Elec & Comp Engr)" in lines[3]


def test_search_with_no_results_says_so():
    assert "No courses found" in search.format_results({"query": "x", "results": []})


@pytest.mark.parametrize(
    "run",
    [
        lambda: search.main(["networks", "--api", CLOSED_PORT]),
        lambda: ingest.main(["--api", CLOSED_PORT]),
    ],
    ids=["search", "ingest"],
)
def test_tools_explain_how_to_start_the_api(run):
    with pytest.raises(SystemExit) as exit_info:
        run()
    assert "Could not reach the BoilerVec API" in str(exit_info.value)
    assert "uvicorn --factory app.main:create_app" in str(exit_info.value)
