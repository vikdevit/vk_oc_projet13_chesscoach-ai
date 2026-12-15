from unittest.mock import Mock
from urllib.parse import quote

from fastapi.testclient import TestClient

from chesscoach_api.core.rate_limit import RateLimiter
from chesscoach_api.main import app
from chesscoach_api.schemas.moves import MovesResponse

client = TestClient(app)


class FakeLichessService:
    async def get_moves(self, fen: str) -> MovesResponse:
        return MovesResponse(
            white=100,
            draws=50,
            black=75,
            moves=[
                {
                    "uci": "e2e4",
                    "san": "e4",
                    "average_rating": 2390,
                    "white": 60,
                    "draws": 30,
                    "black": 40,
                    "opening": {
                        "eco": "B00",
                        "name": "King's Pawn Game",
                    },
                }
            ],
        )


def setup_test_services(monkeypatch) -> None:
    monkeypatch.setattr(
        app.state,
        "lichess",
        FakeLichessService(),
        raising=False,
    )
    monkeypatch.setattr(
        app.state,
        "rate_limiter",
        RateLimiter(max_requests=30, window_seconds=60),
        raising=False,
    )


def test_moves_returns_theoretical_moves(monkeypatch) -> None:
    setup_test_services(monkeypatch)

    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    response = client.get(f"/api/v1/moves/{quote(fen, safe='')}")

    assert response.status_code == 200
    assert response.json()["moves"][0]["san"] == "e4"
    assert response.json()["moves"][0]["average_rating"] == 2390


def test_moves_rejects_invalid_fen() -> None:
    fen = "ceci-n-est-pas-un-fen"
    response = client.get(f"/api/v1/moves/{quote(fen, safe='')}")

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid FEN notation"


def test_moves_rejects_illegal_position() -> None:
    fen = "8/8/8/8/8/8/8/8 w - - 0 1"
    response = client.get(f"/api/v1/moves/{quote(fen, safe='')}")

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid chess position"


def test_moves_returns_429_when_rate_limit_exceeded(monkeypatch) -> None:
    denied_limiter = Mock()
    denied_limiter.is_allowed.return_value = False

    monkeypatch.setattr(
        app.state,
        "rate_limiter",
        denied_limiter,
        raising=False,
    )

    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    response = client.get(f"/api/v1/moves/{quote(fen, safe='')}")

    assert response.status_code == 429
    assert response.json()["detail"] == ("Too many requests. Please try again later.")
