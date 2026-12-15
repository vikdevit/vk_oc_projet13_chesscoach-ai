from fastapi.testclient import TestClient

from chesscoach_api.main import app

client = TestClient(app)


def test_healthcheck_returns_200() -> None:
    response = client.get("/api/v1/healthcheck")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "chesscoach-api",
    }


def test_healthcheck_response_content_type() -> None:
    response = client.get("/api/v1/healthcheck")

    assert response.headers["content-type"] == "application/json"
