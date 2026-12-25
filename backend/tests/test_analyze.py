from unittest.mock import AsyncMock, Mock
from urllib.parse import quote

from fastapi.testclient import TestClient

from chesscoach_api.core.rate_limit import RateLimiter
from chesscoach_api.main import app
from chesscoach_api.schemas.evaluation import EvaluationResponse
from chesscoach_api.schemas.moves import MovesResponse

client = TestClient(app)


class FakeLichessWithMoves:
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
                    "opening": None,
                }
            ],
        )


class FakeLichessWithoutMoves:
    async def get_moves(self, fen: str) -> MovesResponse:
        return MovesResponse(
            white=0,
            draws=0,
            black=0,
            moves=[],
        )


def setup_test_services(monkeypatch, lichess) -> Mock:
    stockfish = Mock()
    stockfish.evaluate.return_value = EvaluationResponse(
        best_move="e2e4",
        evaluation=35,
        mate=None,
        depth=12,
    )

    monkeypatch.setattr(app.state, "lichess", lichess, raising=False)
    monkeypatch.setattr(app.state, "stockfish", stockfish, raising=False)
    monkeypatch.setattr(
        app.state,
        "rate_limiter",
        RateLimiter(max_requests=30, window_seconds=60),
        raising=False,
    )

    return stockfish


def test_analyze_returns_theoretical_moves_without_stockfish(monkeypatch):
    stockfish = setup_test_services(monkeypatch, FakeLichessWithMoves())

    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    response = client.get(f"/api/v1/analyze/{quote(fen, safe='')}")

    assert response.status_code == 200
    assert response.json()["status"] == "theoretical_moves_found"
    assert response.json()["theoretical_moves"]["moves"][0]["san"] == "e4"
    assert response.json()["stockfish_evaluation"] is None
    stockfish.evaluate.assert_not_called()


def test_analyze_uses_stockfish_when_no_theoretical_moves(monkeypatch):
    stockfish = setup_test_services(monkeypatch, FakeLichessWithoutMoves())

    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    response = client.get(f"/api/v1/analyze/{quote(fen, safe='')}")

    assert response.status_code == 200
    assert response.json()["status"] == "no_theoretical_moves"
    assert response.json()["theoretical_moves"] is None
    assert response.json()["stockfish_evaluation"]["best_move"] == "e2e4"
    stockfish.evaluate.assert_called_once()


def test_analyze_uses_stockfish_when_lichess_fails(monkeypatch):
    lichess = Mock()
    lichess.get_moves = AsyncMock(
        side_effect=RuntimeError("Lichess service unavailable")
    )
    stockfish = setup_test_services(monkeypatch, lichess)

    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    response = client.get(f"/api/v1/analyze/{quote(fen, safe='')}")

    assert response.status_code == 200
    assert response.json()["status"] == "no_theoretical_moves"
    assert response.json()["theoretical_moves"] is None
    assert response.json()["stockfish_evaluation"]["best_move"] == "e2e4"
    stockfish.evaluate.assert_called_once()


def test_analyze_rejects_invalid_fen():
    fen = "ceci-n-est-pas-un-fen"
    response = client.get(f"/api/v1/analyze/{quote(fen, safe='')}")

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid FEN notation"


def test_analyze_returns_429_when_rate_limit_exceeded(monkeypatch):
    denied_limiter = Mock()
    denied_limiter.is_allowed.return_value = False

    monkeypatch.setattr(
        app.state,
        "rate_limiter",
        denied_limiter,
        raising=False,
    )

    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    response = client.get(f"/api/v1/analyze/{quote(fen, safe='')}")

    assert response.status_code == 429
    assert response.json()["detail"] == "Too many requests. Please try again later."


def test_analyze_rejects_illegal_chess_position():
    fen = "8/8/8/8/8/8/4k3/4K3 w - - 0 1"
    response = client.get(f"/api/v1/analyze/{quote(fen, safe='')}")

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid chess position"
