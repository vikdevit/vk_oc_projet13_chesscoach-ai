from fastapi import FastAPI
from fastapi.testclient import TestClient

from chesscoach_api.core.exceptions import (
    ExternalServiceException,
    InvalidPositionException,
    register_exception_handlers,
)

exception_app = FastAPI()
register_exception_handlers(exception_app)


@exception_app.get("/test-invalid-position")
async def invalid_position():
    raise InvalidPositionException("Invalid FEN position")


@exception_app.get("/test-external-service")
async def external_service():
    raise ExternalServiceException("Lichess unavailable")


client = TestClient(exception_app)


def test_invalid_position_returns_422() -> None:
    response = client.get("/test-invalid-position")

    assert response.status_code == 422
    assert response.json()["error"] == "INVALID_POSITION"


def test_external_service_returns_503() -> None:
    response = client.get("/test-external-service")

    assert response.status_code == 503
    assert response.json()["error"] == "EXTERNAL_SERVICE_UNAVAILABLE"
