from unittest.mock import AsyncMock, Mock

from fastapi.testclient import TestClient

from chesscoach_api.main import app

client = TestClient(app)


def setup_retrieval(monkeypatch, results=None, side_effect=None):
    service = Mock()
    service.search = AsyncMock(
        return_value=results or [],
        side_effect=side_effect,
    )
    monkeypatch.setattr(
        app.state,
        "knowledge_retrieval",
        service,
        raising=False,
    )
    return service


def test_vector_search_returns_results(monkeypatch):
    results = [
        {
            "id": 1,
            "distance": 0.95,
            "entity": {
                "content": "La défense sicilienne commence par 1.e4 c5.",
                "title": "Défense sicilienne",
                "source": "sicilian_defense.md",
                "chunk_index": 0,
            },
        },
        {
            "id": 2,
            "distance": 0.87,
            "entity": {
                "content": "Les Noirs contestent le centre de manière asymétrique.",
                "title": "Défense sicilienne",
                "source": "sicilian_defense.md",
                "chunk_index": 1,
            },
        },
    ]
    service = setup_retrieval(monkeypatch, results=results)

    response = client.post(
        "/api/v1/vector-search",
        json={"query": "Explique la défense sicilienne", "limit": 2},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2
    assert data["query"] == "Explique la défense sicilienne"
    assert data["results"][0]["title"] == "Défense sicilienne"
    assert data["results"][0]["score"] == 0.95
    assert data["results"][1]["chunk_index"] == 1

    service.search.assert_awaited_once_with(
        query="Explique la défense sicilienne",
        limit=2,
    )


def test_vector_search_returns_empty_results(monkeypatch):
    setup_retrieval(monkeypatch)

    response = client.post(
        "/api/v1/vector-search",
        json={"query": "Position inconnue"},
    )

    assert response.status_code == 200
    assert response.json()["results"] == []
    assert response.json()["total"] == 0


def test_vector_search_returns_503_without_service(monkeypatch):
    monkeypatch.setattr(
        app.state,
        "knowledge_retrieval",
        None,
        raising=False,
    )

    response = client.post(
        "/api/v1/vector-search",
        json={"query": "Défense sicilienne"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == ("Knowledge retrieval service is unavailable")


def test_vector_search_returns_503_when_service_fails(monkeypatch):
    setup_retrieval(
        monkeypatch,
        side_effect=RuntimeError("Milvus unavailable"),
    )

    response = client.post(
        "/api/v1/vector-search",
        json={"query": "Défense sicilienne"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Knowledge search failed"


def test_vector_search_rejects_empty_query(monkeypatch):
    setup_retrieval(monkeypatch)

    response = client.post(
        "/api/v1/vector-search",
        json={"query": ""},
    )

    assert response.status_code == 422


def test_vector_search_rejects_invalid_limit(monkeypatch):
    setup_retrieval(monkeypatch)

    response = client.post(
        "/api/v1/vector-search",
        json={"query": "Défense sicilienne", "limit": 21},
    )

    assert response.status_code == 422
