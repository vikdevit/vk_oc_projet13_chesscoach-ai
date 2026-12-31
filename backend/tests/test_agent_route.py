from unittest.mock import AsyncMock, Mock

from fastapi.testclient import TestClient

from chesscoach_api.core.rate_limit import RateLimiter
from chesscoach_api.main import app

client = TestClient(app)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

KINGS_ONLY_FEN = "8/8/8/8/8/8/4k3/7K w - - 0 1"

SUCCESS_RESULT = {
    "fen": START_FEN,
    "analysis": {
        "fen": START_FEN,
        "status": "theoretical_moves_found",
        "theoretical_moves": {
            "white": 100,
            "draws": 50,
            "black": 75,
            "moves": [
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
            "opening": None,
        },
        "stockfish_evaluation": None,
    },
    "response": "Le coup e4 contrôle le centre et libère les pièces.",
    "key_ideas": ["Contrôle du centre", "Développement"],
    "recommendations": ["Développer les pièces mineures"],
}


def setup_agent(monkeypatch, graph=None, limiter=None):
    if graph is None:
        graph = Mock()
        graph.ainvoke = AsyncMock(return_value=SUCCESS_RESULT)

    if limiter is None:
        limiter = RateLimiter(max_requests=30, window_seconds=60)

    monkeypatch.setattr(app.state, "agent_graph", graph, raising=False)
    monkeypatch.setattr(app.state, "rate_limiter", limiter, raising=False)

    return graph


def test_agent_returns_educational_response(monkeypatch):
    graph = setup_agent(monkeypatch)

    response = client.post(
        "/api/v1/agent",
        json={
            "fen": START_FEN,
            "question": "Pourquoi jouer e4 ?",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["analysis"]["status"] == "theoretical_moves_found"
    assert data["explanation"].startswith("Le coup e4")
    assert data["key_ideas"] == ["Contrôle du centre", "Développement"]
    assert data["recommendations"] == ["Développer les pièces mineures"]

    assert data["position"]["side_to_move"] == "blancs"
    assert data["position"]["is_check"] is False
    assert data["position"]["is_checkmate"] is False

    graph.ainvoke.assert_awaited_once()


def test_agent_forwards_move_history_to_graph(monkeypatch):
    graph = setup_agent(monkeypatch)
    current_fen = (
        "r1bqkbnr/ppp1pppp/2n5/3p4/4P3/5N2/"
        "PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    )
    move_history = ["e4", "d5", "Nf3", "Nc6"]

    response = client.post(
        "/api/v1/agent",
        json={
            "fen": current_fen,
            "question": "Explique cette position",
            "move_history": move_history,
        },
    )

    assert response.status_code == 200
    graph.ainvoke.assert_awaited_once()
    assert graph.ainvoke.await_args.args[0]["move_history"] == move_history


def test_agent_returns_authoritative_position_context(monkeypatch):
    graph = setup_agent(monkeypatch)

    response = client.post(
        "/api/v1/agent",
        json={
            "fen": KINGS_ONLY_FEN,
            "question": "Décris les pièces présentes.",
        },
    )

    assert response.status_code == 200

    data = response.json()
    position = data["position"]

    assert position["fen"] == KINGS_ONLY_FEN

    assert sorted(position["pieces"], key=lambda piece: piece["square"]) == [
        {
            "color": "noirs",
            "piece": "roi",
            "square": "e2",
        },
        {
            "color": "blancs",
            "piece": "roi",
            "square": "h1",
        },
    ]

    assert position["side_to_move"] == "blancs"
    assert position["is_check"] is False
    assert position["is_checkmate"] is False
    assert position["is_stalemate"] is False
    assert position["legal_moves_count"] == len(position["legal_moves"])
    assert "h1g1" in position["legal_moves"]

    graph.ainvoke.assert_awaited_once()


def test_agent_rejects_invalid_fen(monkeypatch):
    setup_agent(monkeypatch, graph=None)

    response = client.post(
        "/api/v1/agent",
        json={
            "fen": "ceci-n-est-pas-un-fen",
            "question": "Explique cette position",
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid FEN notation"


def test_agent_returns_503_without_graph(monkeypatch):
    monkeypatch.setattr(app.state, "agent_graph", None, raising=False)

    response = client.post(
        "/api/v1/agent",
        json={
            "fen": START_FEN,
            "question": "Explique cette position",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "AI agent unavailable: local Ollama provider is not configured"
    )


def test_agent_returns_429_when_rate_limit_exceeded(monkeypatch):
    denied_limiter = Mock()
    denied_limiter.is_allowed.return_value = False
    setup_agent(monkeypatch, limiter=denied_limiter)

    response = client.post(
        "/api/v1/agent",
        json={
            "fen": START_FEN,
            "question": "Explique cette position",
        },
    )

    assert response.status_code == 429
    assert response.json()["detail"] == "Too many requests. Please try again later."


def test_agent_returns_503_when_graph_fails(monkeypatch):
    graph = Mock()
    graph.ainvoke = AsyncMock(side_effect=RuntimeError("Graph unavailable"))
    setup_agent(monkeypatch, graph=graph)

    response = client.post(
        "/api/v1/agent",
        json={
            "fen": START_FEN,
            "question": "Explique cette position",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "AI agent execution failed"
    graph.ainvoke.assert_awaited_once()



def test_agent_rejects_invalid_san_history(monkeypatch):
    graph = setup_agent(monkeypatch)

    response = client.post(
        "/api/v1/agent",
        json={
            "fen": START_FEN,
            "question": "Analyse cette partie",
            "move_history": ["e4", "coup_inexistant"],
        },
    )

    assert response.status_code == 422
    assert "Invalid SAN move history" in response.json()["detail"]
    graph.ainvoke.assert_not_awaited()


def test_agent_rejects_history_that_does_not_match_fen(monkeypatch):
    graph = setup_agent(monkeypatch)

    response = client.post(
        "/api/v1/agent",
        json={
            "fen": START_FEN,
            "question": "Analyse cette partie",
            "move_history": ["e4", "e5"],
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Move history does not match the supplied FEN"
    )
    graph.ainvoke.assert_not_awaited()
