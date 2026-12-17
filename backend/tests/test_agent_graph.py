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
