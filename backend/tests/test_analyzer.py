from unittest.mock import AsyncMock, Mock

import chess
import pytest

from chesscoach_api.schemas.analysis import AnalysisResponse
from chesscoach_api.schemas.evaluation import EvaluationResponse
from chesscoach_api.schemas.moves import MovesResponse
from chesscoach_api.services.analyzer import ChessAnalyzerService


@pytest.fixture
def stockfish():
    service = Mock()
    service.evaluate.return_value = EvaluationResponse(
        best_move="e2e4",
        evaluation=35,
        mate=None,
        depth=12,
    )
    return service


@pytest.fixture
def lichess_with_moves():
    service = Mock()
    service.get_moves = AsyncMock(
        return_value=MovesResponse(
            white=100,
            draws=50,
            black=80,
            moves=[
                {
                    "uci": "e2e4",
                    "san": "e4",
                    "average_rating": 2500,
                    "white": 60,
                    "draws": 20,
                    "black": 20,
                    "opening": None,
                }
            ],
            opening=None,
        )
    )
    return service


@pytest.fixture
def lichess_without_moves():
    service = Mock()
    service.get_moves = AsyncMock(
        return_value=MovesResponse(
            white=0,
            draws=0,
            black=0,
            moves=[],
            opening=None,
        )
    )
    return service


@pytest.mark.anyio
async def test_analyzer_returns_theoretical_moves_without_stockfish(
    lichess_with_moves,
    stockfish,
):
    analyzer = ChessAnalyzerService(
        lichess=lichess_with_moves,
        stockfish=stockfish,
    )

    result = await analyzer.analyze(chess.STARTING_FEN)

    assert isinstance(result, AnalysisResponse)
    assert result.status == "theoretical_moves_found"
    assert result.theoretical_moves is not None
    assert len(result.theoretical_moves.moves) == 1
    assert result.stockfish_evaluation is None

    lichess_with_moves.get_moves.assert_awaited_once()
    stockfish.evaluate.assert_not_called()


@pytest.mark.anyio
async def test_analyzer_uses_stockfish_when_no_theoretical_moves(
    lichess_without_moves,
    stockfish,
):
    analyzer = ChessAnalyzerService(
        lichess=lichess_without_moves,
        stockfish=stockfish,
    )

    result = await analyzer.analyze(chess.STARTING_FEN)

    assert isinstance(result, AnalysisResponse)
    assert result.status == "no_theoretical_moves"
    assert result.theoretical_moves is not None
    assert result.theoretical_moves.moves == []
    assert result.stockfish_evaluation is not None
    assert result.stockfish_evaluation.best_move == "e2e4"

    lichess_without_moves.get_moves.assert_awaited_once()
    stockfish.evaluate.assert_called_once()


@pytest.mark.anyio
async def test_analyzer_uses_stockfish_when_lichess_times_out(stockfish):
    lichess = Mock()
    lichess.get_moves = AsyncMock(
        side_effect=RuntimeError("Lichess API request timed out")
    )

    analyzer = ChessAnalyzerService(
        lichess=lichess,
        stockfish=stockfish,
    )

    result = await analyzer.analyze(chess.STARTING_FEN)

    assert result.status == "no_theoretical_moves"
    assert result.theoretical_moves is None
    assert result.stockfish_evaluation is not None
    assert result.stockfish_evaluation.best_move == "e2e4"

    lichess.get_moves.assert_awaited_once()
    stockfish.evaluate.assert_called_once()


@pytest.mark.anyio
async def test_analyzer_rejects_invalid_fen(
    lichess_with_moves,
    stockfish,
):
    analyzer = ChessAnalyzerService(
        lichess=lichess_with_moves,
        stockfish=stockfish,
    )

    with pytest.raises(ValueError):
        await analyzer.analyze("invalid-fen")

    lichess_with_moves.get_moves.assert_not_awaited()
    stockfish.evaluate.assert_not_called()
