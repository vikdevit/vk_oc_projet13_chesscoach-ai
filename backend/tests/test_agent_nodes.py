from unittest.mock import AsyncMock

import pytest

from chesscoach_api.agent.nodes import build_analyze_position_node
from chesscoach_api.schemas.analysis import AnalysisResponse
from chesscoach_api.schemas.evaluation import EvaluationResponse


@pytest.fixture
def fake_analyzer():
    analyzer = AsyncMock()

    analyzer.analyze.return_value = AnalysisResponse(
        fen="startpos",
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


@pytest.mark.asyncio
async def test_analyze_position_node_success(fake_analyzer):
    node = build_analyze_position_node(fake_analyzer)

    state = {
        "fen": "startpos",
        "question": "What is the best move?",
    }

    result = await node(state)

    fake_analyzer.analyze.assert_awaited_once_with("startpos")

    assert result["fen"] == "startpos"
    assert result["analysis"]["status"] == "no_theoretical_moves"
    assert result["analysis"]["stockfish_evaluation"]["best_move"] == "e2e4"
    assert "errors" not in result


@pytest.mark.asyncio
async def test_analyze_position_node_missing_fen(fake_analyzer):
    node = build_analyze_position_node(fake_analyzer)

    result = await node({"question": "Explain this position"})

    fake_analyzer.analyze.assert_not_awaited()

    assert "errors" in result
    assert "Missing FEN" in result["errors"][0]


@pytest.mark.asyncio
async def test_analyze_position_node_service_error(fake_analyzer):
    fake_analyzer.analyze.side_effect = RuntimeError("Analysis service unavailable")

    node = build_analyze_position_node(fake_analyzer)

    state = {
        "fen": "invalid-position",
        "errors": ["Previous error"],
    }

    result = await node(state)

    assert result["errors"] == [
        "Previous error",
        "Analysis service unavailable",
    ]
