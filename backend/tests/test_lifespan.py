from unittest.mock import AsyncMock, Mock, patch

import pytest

from chesscoach_api.main import app, lifespan


@pytest.mark.asyncio
async def test_lifespan_initializes_ollama_and_graph():
    fake_stockfish = Mock()
    fake_lichess = Mock()
    fake_provider = Mock()
    fake_provider.aclose = AsyncMock()
    fake_graph = Mock()

    with (
        patch(
            "chesscoach_api.main.StockfishService",
            return_value=fake_stockfish,
        ),
        patch(
            "chesscoach_api.main.LichessService",
            return_value=fake_lichess,
        ),
        patch(
            "chesscoach_api.main.OllamaProvider",
            return_value=fake_provider,
        ) as mock_provider,
        patch(
            "chesscoach_api.main.build_chesscoach_graph",
            return_value=fake_graph,
        ) as mock_graph,
    ):
        async with lifespan(app):
            assert app.state.stockfish is fake_stockfish
            assert app.state.lichess is fake_lichess
            assert app.state.ollama_provider is fake_provider
            assert app.state.agent_graph is fake_graph

        mock_provider.assert_called_once()
        mock_graph.assert_called_once()

    fake_provider.aclose.assert_awaited_once()
    fake_stockfish.close.assert_called_once()
