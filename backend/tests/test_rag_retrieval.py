from unittest.mock import AsyncMock, Mock

import pytest

from chesscoach_api.rag.retrieval import KnowledgeRetrievalService


@pytest.fixture
def services():
    embedding_service = Mock()
    embedding_service.embed = AsyncMock(return_value=[0.1, 0.2, 0.3])
    embedding_service.aclose = AsyncMock()

    vector_store = Mock()
    vector_store.search.return_value = [
        {
            "id": 1,
            "distance": 0.95,
            "entity": {
                "content": "La défense sicilienne commence par 1.e4 c5.",
                "title": "Défense sicilienne",
                "source": "sicilian_defense.md",
                "chunk_index": 0,
            },
        }
    ]

    return embedding_service, vector_store


@pytest.mark.asyncio
async def test_search_embeds_query_and_searches_milvus(services):
    embedding_service, vector_store = services
    service = KnowledgeRetrievalService(embedding_service, vector_store)

    results = await service.search("  Défense sicilienne  ", limit=3)

    embedding_service.embed.assert_awaited_once_with("Défense sicilienne")
    vector_store.search.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        limit=3,
    )
    assert results == vector_store.search.return_value


@pytest.mark.asyncio
async def test_search_uses_default_limit(services):
    embedding_service, vector_store = services
    service = KnowledgeRetrievalService(embedding_service, vector_store)

    await service.search("Défense sicilienne")

    vector_store.search.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        limit=5,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["", "   ", None])
async def test_search_rejects_empty_query(services, query):
    embedding_service, vector_store = services
    service = KnowledgeRetrievalService(embedding_service, vector_store)

    with pytest.raises(ValueError, match="must not be empty"):
        await service.search(query)

    embedding_service.embed.assert_not_awaited()
    vector_store.search.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, 21, -1])
async def test_search_rejects_invalid_limit(services, limit):
    embedding_service, vector_store = services
    service = KnowledgeRetrievalService(embedding_service, vector_store)

    with pytest.raises(ValueError, match="between 1 and 20"):
        await service.search("Défense sicilienne", limit=limit)

    embedding_service.embed.assert_not_awaited()
    vector_store.search.assert_not_called()


@pytest.mark.asyncio
async def test_search_rejects_non_integer_limit(services):
    embedding_service, vector_store = services
    service = KnowledgeRetrievalService(embedding_service, vector_store)

    with pytest.raises(TypeError, match="must be an integer"):
        await service.search("Défense sicilienne", limit=True)

    embedding_service.embed.assert_not_awaited()
    vector_store.search.assert_not_called()


@pytest.mark.asyncio
async def test_search_propagates_embedding_error(services):
    embedding_service, vector_store = services
    embedding_service.embed.side_effect = RuntimeError("Ollama unavailable")
    service = KnowledgeRetrievalService(embedding_service, vector_store)

    with pytest.raises(RuntimeError, match="Ollama unavailable"):
        await service.search("Défense sicilienne")

    vector_store.search.assert_not_called()


@pytest.mark.asyncio
async def test_search_propagates_milvus_error(services):
    embedding_service, vector_store = services
    vector_store.search.side_effect = RuntimeError("Milvus unavailable")
    service = KnowledgeRetrievalService(embedding_service, vector_store)

    with pytest.raises(RuntimeError, match="Milvus unavailable"):
        await service.search("Défense sicilienne")


@pytest.mark.asyncio
async def test_aclose_closes_embedding_service(services):
    embedding_service, vector_store = services
    service = KnowledgeRetrievalService(embedding_service, vector_store)

    await service.aclose()

    embedding_service.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_aclose_closes_both_services(services):
    embedding_service, vector_store = services
    service = KnowledgeRetrievalService(embedding_service, vector_store)

    await service.aclose()

    embedding_service.aclose.assert_awaited_once()
    vector_store.close.assert_called_once()


@pytest.mark.asyncio
async def test_aclose_closes_milvus_when_embedding_close_fails(services):
    embedding_service, vector_store = services
    embedding_service.aclose.side_effect = RuntimeError("Ollama close failed")
    service = KnowledgeRetrievalService(embedding_service, vector_store)

    with pytest.raises(RuntimeError, match="Ollama close failed"):
        await service.aclose()

    vector_store.close.assert_called_once()
