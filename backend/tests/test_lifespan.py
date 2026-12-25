from unittest.mock import AsyncMock, Mock, patch

import pytest

from chesscoach_api.main import app, lifespan


@pytest.mark.asyncio
async def test_lifespan_initializes_all_services():
    fake_stockfish = Mock()
    fake_lichess = Mock()
    fake_provider = Mock()
    fake_provider.aclose = AsyncMock()

    fake_embedding = Mock()
    fake_embedding.aclose = AsyncMock()

    fake_vector_store = Mock()
    fake_retrieval = Mock()
    fake_retrieval.aclose = AsyncMock()

    fake_graph = Mock()

    with (
        patch("chesscoach_api.main.StockfishService", return_value=fake_stockfish),
        patch("chesscoach_api.main.LichessService", return_value=fake_lichess),
        patch("chesscoach_api.main.OllamaProvider", return_value=fake_provider),
        patch(
            "chesscoach_api.main.OllamaEmbeddingService",
            return_value=fake_embedding,
        ),
        patch(
            "chesscoach_api.main.MilvusVectorStore",
            return_value=fake_vector_store,
        ),
        patch(
            "chesscoach_api.main.KnowledgeRetrievalService",
            return_value=fake_retrieval,
        ) as mock_retrieval,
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
            assert app.state.knowledge_retrieval is fake_retrieval

        mock_graph.assert_called_once()
        mock_retrieval.assert_called_once_with(
            embedding_service=fake_embedding,
            vector_store=fake_vector_store,
        )

    fake_retrieval.aclose.assert_awaited_once()
    fake_provider.aclose.assert_awaited_once()
    fake_stockfish.close.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_starts_without_milvus():
    fake_stockfish = Mock()
    fake_lichess = Mock()
    fake_provider = Mock()
    fake_provider.aclose = AsyncMock()

    with (
        patch("chesscoach_api.main.StockfishService", return_value=fake_stockfish),
        patch("chesscoach_api.main.LichessService", return_value=fake_lichess),
        patch("chesscoach_api.main.OllamaProvider", return_value=fake_provider),
        patch(
            "chesscoach_api.main.MilvusVectorStore",
            side_effect=RuntimeError("Milvus unavailable"),
        ),
        patch("chesscoach_api.main.build_chesscoach_graph", return_value=Mock()),
    ):
        async with lifespan(app):
            assert app.state.agent_graph is not None
            assert app.state.knowledge_retrieval is None

    fake_provider.aclose.assert_awaited_once()
    fake_stockfish.close.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_closes_milvus_if_embedding_initialization_fails():
    fake_stockfish = Mock()
    fake_lichess = Mock()
    fake_provider = Mock()
    fake_provider.aclose = AsyncMock()

    fake_vector_store = Mock()

    with (
        patch("chesscoach_api.main.StockfishService", return_value=fake_stockfish),
        patch("chesscoach_api.main.LichessService", return_value=fake_lichess),
        patch("chesscoach_api.main.OllamaProvider", return_value=fake_provider),
        patch(
            "chesscoach_api.main.MilvusVectorStore",
            return_value=fake_vector_store,
        ),
        patch(
            "chesscoach_api.main.OllamaEmbeddingService",
            side_effect=RuntimeError("Ollama embeddings unavailable"),
        ),
        patch("chesscoach_api.main.build_chesscoach_graph", return_value=Mock()),
    ):
        async with lifespan(app):
            assert app.state.knowledge_retrieval is None

    fake_vector_store.close.assert_called_once()
    fake_provider.aclose.assert_awaited_once()
    fake_stockfish.close.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_closes_embedding_if_retrieval_initialization_fails():
    fake_stockfish = Mock()
    fake_lichess = Mock()
    fake_provider = Mock()
    fake_provider.aclose = AsyncMock()

    fake_embedding = Mock()
    fake_embedding.aclose = AsyncMock()

    fake_vector_store = Mock()

    with (
        patch("chesscoach_api.main.StockfishService", return_value=fake_stockfish),
        patch("chesscoach_api.main.LichessService", return_value=fake_lichess),
        patch("chesscoach_api.main.OllamaProvider", return_value=fake_provider),
        patch(
            "chesscoach_api.main.MilvusVectorStore",
            return_value=fake_vector_store,
        ),
        patch(
            "chesscoach_api.main.OllamaEmbeddingService",
            return_value=fake_embedding,
        ),
        patch(
            "chesscoach_api.main.KnowledgeRetrievalService",
            side_effect=RuntimeError("Retrieval initialization failed"),
        ),
        patch("chesscoach_api.main.build_chesscoach_graph", return_value=Mock()),
    ):
        async with lifespan(app):
            assert app.state.knowledge_retrieval is None

    fake_embedding.aclose.assert_awaited_once()
    fake_vector_store.close.assert_called_once()
    fake_provider.aclose.assert_awaited_once()
    fake_stockfish.close.assert_called_once()
