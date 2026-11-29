import pytest
from fastapi.testclient import TestClient

from app.embed import FakeEmbedder
from app.ingest import ingest
from app.main import create_app
from tests.app_helpers import fixture_courses, post_via

COURSES = fixture_courses()


@pytest.fixture
def client(tmp_path):
    app = create_app(
        index_dir=tmp_path, embedder=FakeEmbedder(), search_limit="20/minute"
    )
    with TestClient(app) as client:
        ingest(COURSES, FakeEmbedder(), post_via(client))
        yield client


def test_health_counts_courses(client):
    assert client.get("/api/health").json() == {
        "status": "ok",
        "courses": 12,
        "embedder": "fake",
    }


def test_search_finds_the_matching_course(client):
    body = client.get("/api/search", params={"q": "systems programming", "k": 3}).json()
    assert body["query"] == "systems programming"
    top = body["results"][0]
    assert top["code"] == "CS 25200"
    assert top["title"] == "Systems Programming"
    assert top["credits"] == 4.0
    assert 0 < top["score"] <= 1
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)


def test_reingesting_changes_nothing(client):
    assert ingest(COURSES, FakeEmbedder(), post_via(client)) == {
        "inserted": 0,
        "updated": 0,
        "unchanged": 12,
    }


@pytest.mark.parametrize(
    "params",
    [
        {"q": ""},
        {"q": "   "},
        {"q": "x" * 201},
        {"q": "math", "k": 0},
        {"q": "a", "k": 51},
    ],
)
def test_bad_search_requests_are_rejected(client, params):
    assert client.get("/api/search", params=params).status_code == 422


def test_upsert_rejects_wrong_dimension(client):
    response = client.post(
        "/api/upsert", json={"items": [{"key": "x", "vector": [1.0, 2.0], "meta": {}}]}
    )
    assert response.status_code == 422


def test_upsert_limits_batch_size(client):
    items = [{"key": f"k{i}", "vector": [1.0] * 512} for i in range(101)]
    assert client.post("/api/upsert", json={"items": items}).status_code == 422


def test_search_is_rate_limited(tmp_path):
    app = create_app(
        index_dir=tmp_path, embedder=FakeEmbedder(), search_limit="3/minute"
    )
    with TestClient(app) as client:
        codes = [
            client.get("/api/search", params={"q": "art"}).status_code for _ in range(4)
        ]
    assert codes == [200, 200, 200, 429]


def test_index_survives_a_restart(tmp_path):
    def make() -> TestClient:
        return TestClient(create_app(index_dir=tmp_path, embedder=FakeEmbedder()))

    with make() as client:
        ingest(COURSES, FakeEmbedder(), post_via(client))
    with make() as client:
        assert client.get("/api/health").json()["courses"] == 12
        top = client.get("/api/search", params={"q": "nutrition"}).json()["results"][0]
        assert top["code"] == "NUTR 30300"


def test_snapshot_endpoint_compacts_the_wal(client):
    item = {"key": "extra", "vector": [0.5] * 512, "meta": {"code": "X 10000"}}
    assert client.post("/api/upsert", json={"items": [item]}).status_code == 200
    body = client.post("/api/snapshot").json()
    assert body["wal_bytes"] == 0
    assert client.get("/api/health").json()["courses"] == 13


class BrokenEmbedder(FakeEmbedder):
    def embed(self, texts):
        raise RuntimeError("embedding provider is down")


def test_search_reports_503_when_embeddings_fail(tmp_path):
    app = create_app(index_dir=tmp_path, embedder=BrokenEmbedder())
    with TestClient(app) as client:
        response = client.get("/api/search", params={"q": "biology"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Search is temporarily unavailable."}
