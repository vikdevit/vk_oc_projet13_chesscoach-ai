from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from chesscoach_api.agent.graph import build_chesscoach_graph
from chesscoach_api.schemas.analysis import AnalysisResponse
from chesscoach_api.schemas.evaluation import EvaluationResponse

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@pytest.fixture
def fake_analyzer():
    analyzer = AsyncMock()

    analyzer.analyze.return_value = AnalysisResponse(
        fen=STARTING_FEN,
        status="no_theoretical_moves",
        theoretical_moves=None,
        stockfish_evaluation=EvaluationResponse(
            best_move="e2e4",
            evaluation=30,
            mate=None,
            depth=12,
        ),
    )

    return analyzer


@pytest.fixture
def fake_provider():
    provider = AsyncMock()

    provider.generate.return_value = (
        '{"explanation": "Les Blancs contrôlent le centre.", '
        '"key_ideas": ["Développement", "Contrôle du centre"], '
        '"recommendations": ["Développer les pièces mineures"]}'
    )

    return provider


@pytest.mark.asyncio
async def test_chesscoach_graph_executes_full_workflow(
    fake_analyzer,
    fake_provider,
):
    graph = build_chesscoach_graph(fake_analyzer, fake_provider)

    initial_state = {
        "fen": STARTING_FEN,
        "question": "Explique cette position",
    }

    result = await graph.ainvoke(initial_state)

    fake_analyzer.analyze.assert_awaited_once_with(STARTING_FEN)
    fake_provider.generate.assert_awaited_once()

    assert result["analysis"]["status"] == "no_theoretical_moves"
    assert result["response"] == "Les Blancs contrôlent le centre."
    assert result["key_ideas"] == ["Développement", "Contrôle du centre"]
    assert result["recommendations"] == ["Développer les pièces mineures"]
    assert "errors" not in result


@pytest.mark.asyncio
async def test_chesscoach_graph_stops_after_analysis_error(
    fake_analyzer,
    fake_provider,
):
    fake_analyzer.analyze.side_effect = RuntimeError("Analysis service unavailable")

    graph = build_chesscoach_graph(fake_analyzer, fake_provider)

    initial_state = {
        "fen": STARTING_FEN,
        "question": "Explique cette position",
    }

    result = await graph.ainvoke(initial_state)

    fake_analyzer.analyze.assert_awaited_once_with(STARTING_FEN)
    fake_provider.generate.assert_not_awaited()

    assert result["errors"] == ["Analysis service unavailable"]
    assert "analysis" not in result
    assert "response" not in result


@pytest.mark.asyncio
async def test_video_search_node_continues_when_youtube_fails(caplog):
    from chesscoach_api.agent.graph import build_video_search_node

    youtube_service = AsyncMock()
    youtube_service.enabled = True
    youtube_service.search_videos.side_effect = RuntimeError(
        "YouTube API unavailable"
    )

    node = build_video_search_node(youtube_service)

    with caplog.at_level("ERROR"):
        result = await node(
            {
                "analysis": {
                    "theoretical_moves": {
                        "opening": {"name": "English Defense"}
                    }
                }
            }
        )

    youtube_service.search_videos.assert_awaited_once_with("English Defense")
    assert result == {"videos": []}
    assert "YouTube search failed" in caplog.text


@pytest.mark.asyncio
async def test_video_search_recovers_opening_from_previous_position():
    from chesscoach_api.agent.graph import build_video_search_node

    current_fen = (
        "r1bqkbnr/ppp1pppp/2n5/3p4/4P3/5N2/"
        "PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    )
    move_history = ["e4", "d5", "Nf3", "Nc6"]

    youtube_service = AsyncMock()
    youtube_service.enabled = True
    youtube_service.search_videos.return_value = [{"title": "Scandinavian tutorial"}]

    lichess_service = AsyncMock()
    lichess_service.get_moves.side_effect = [
        SimpleNamespace(opening=SimpleNamespace(name="King's Pawn Game")),
        SimpleNamespace(opening=SimpleNamespace(name="Scandinavian Defense")),
        SimpleNamespace(
            opening=SimpleNamespace(name="Zukertort Opening: Tennison Gambit")
        ),
    ]

    node = build_video_search_node(youtube_service, lichess_service)
    result = await node(
        {
            "fen": current_fen,
            "move_history": move_history,
            "analysis": {
                "theoretical_moves": {
                    "opening": None,
                }
            },
        }
    )

    assert result["videos"] == [{"title": "Scandinavian tutorial"}]
    # The generic first-move label is skipped; the first specific opening
    # in the actual move order wins over a later transposition label.
    assert lichess_service.get_moves.await_count == 2
    youtube_service.search_videos.assert_awaited_once_with("Scandinavian Defense")


@pytest.mark.asyncio
async def test_video_search_uses_current_position_for_italian_game():
    from chesscoach_api.agent.graph import build_video_search_node

    current_fen = (
        "r1bqk1nr/pppp1ppp/2n5/4p3/2B1P3/"
        "5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"
    )

    youtube_service = AsyncMock()
    youtube_service.enabled = True
    youtube_service.search_videos.return_value = [
        {"title": "Italian Game tutorial"}
    ]

    lichess_service = AsyncMock()
    lichess_service.get_moves.return_value = SimpleNamespace(
        opening=SimpleNamespace(name="Italian Game")
    )

    node = build_video_search_node(youtube_service, lichess_service)
    result = await node({
        "fen": current_fen,
        "move_history": ["e4", "e5", "Nf3", "Nc6", "Bc4"],
        "analysis": {
            "status": "no_theoretical_moves",
            "theoretical_moves": None,
        },
    })

    lichess_service.get_moves.assert_awaited_once_with(current_fen)
    youtube_service.search_videos.assert_awaited_once_with("Italian Game")
    assert result["videos"] == [{"title": "Italian Game tutorial"}]


@pytest.mark.asyncio
async def test_video_search_uses_preserved_opening_without_theoretical_moves():
    from chesscoach_api.agent.graph import build_video_search_node

    youtube_service = AsyncMock()
    youtube_service.enabled = True
    youtube_service.search_videos.return_value = [
        {"title": "Italian Game tutorial"}
    ]

    node = build_video_search_node(youtube_service)

    result = await node({
        "analysis": {
            "status": "no_theoretical_moves",
            "theoretical_moves": {
                "white": 0,
                "draws": 0,
                "black": 0,
                "moves": [],
                "opening": {"eco": "C50", "name": "Italian Game"},
            },
        }
    })

    youtube_service.search_videos.assert_awaited_once_with("Italian Game")
    assert result["videos"] == [{"title": "Italian Game tutorial"}]
