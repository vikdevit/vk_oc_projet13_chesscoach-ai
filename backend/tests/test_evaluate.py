from urllib.parse import quote

from fastapi.testclient import TestClient

from chesscoach_api.main import app

client = TestClient(app)


class FakeStockfishService:
    def evaluate(self, board, depth: int = 12) -> dict:
        return {
            "best_move": "e2e4",
            "evaluation": 40,
            "mate": None,
            "depth": depth,
        }


def test_evaluate_returns_position_analysis(monkeypatch) -> None:
    monkeypatch.setattr(
        app.state,
        "stockfish",
        FakeStockfishService(),
        raising=False,
    )

    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    response = client.get(f"/api/v1/evaluate/{quote(fen, safe='')}")

    assert response.status_code == 200
    assert response.json() == {
        "best_move": "e2e4",
        "evaluation": 40,
        "mate": None,
        "depth": 12,
    }


def test_evaluate_rejects_invalid_fen() -> None:
    fen = "ceci-n-est-pas-un-fen"
    response = client.get(f"/api/v1/evaluate/{quote(fen, safe='')}")

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid FEN notation"


def test_evaluate_rejects_illegal_position() -> None:
    fen = "8/8/8/8/8/8/8/8 w - - 0 1"
    response = client.get(f"/api/v1/evaluate/{quote(fen, safe='')}")

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid chess position"
