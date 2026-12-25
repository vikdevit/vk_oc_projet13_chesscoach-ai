import math

import httpx
import pytest

from chesscoach_api.rag.embeddings import OllamaEmbeddingService


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(
        "chesscoach_api.rag.embeddings.settings.ollama_embedding_model",
        "test-model",
    )
    monkeypatch.setattr(
        "chesscoach_api.rag.embeddings.settings.ollama_embedding_dimension",
        3,
    )

    return OllamaEmbeddingService()


@pytest.mark.asyncio
async def test_embed_returns_valid_vector(service):
    def handler(request):
        return httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2, 0.3]]},
        )

    await service.client.aclose()
    service.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
    )

    try:
        vector = await service.embed("Ouverture italienne")

        assert vector == [0.1, 0.2, 0.3]
        assert len(vector) == 3
        assert all(math.isfinite(value) for value in vector)
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_embed_rejects_empty_text(service):
    try:
        with pytest.raises(ValueError, match="must not be empty"):
            await service.embed("   ")
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_embed_rejects_missing_embeddings(service):
    def handler(request):
        return httpx.Response(200, json={})

    await service.client.aclose()
    service.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
    )

    try:
        with pytest.raises(ValueError, match="no embeddings"):
            await service.embed("Test")
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_embed_rejects_wrong_dimension(service):
    def handler(request):
        return httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2]]},
        )

    await service.client.aclose()
    service.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
    )

    try:
        with pytest.raises(ValueError, match="Expected 3 dimensions"):
            await service.embed("Test")
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_embed_rejects_non_numeric_values(service):
    def handler(request):
        return httpx.Response(
            200,
            json={"embeddings": [[0.1, "invalid", 0.3]]},
        )

    await service.client.aclose()
    service.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
    )

    try:
        with pytest.raises(ValueError, match="invalid numeric values"):
            await service.embed("Test")
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_embed_rejects_non_finite_values(service):
    def handler(request):
        return httpx.Response(
            200,
            content=b'{"embeddings": [[0.1, NaN, 0.3]]}',
            headers={"Content-Type": "application/json"},
        )

    await service.client.aclose()
    service.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
    )

    try:
        with pytest.raises(ValueError, match="invalid numeric values"):
            await service.embed("Test")
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_embed_propagates_http_errors(service):
    def handler(request):
        return httpx.Response(500, json={"error": "Internal server error"})

    await service.client.aclose()
    service.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
    )

    try:
        with pytest.raises(httpx.HTTPStatusError):
            await service.embed("Test")
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_embed_rejects_invalid_vector_type(service):
    def handler(request):
        return httpx.Response(
            200,
            json={"embeddings": ["invalid"]},
        )

    await service.client.aclose()
    service.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
    )

    try:
        with pytest.raises(TypeError, match="invalid embedding type"):
            await service.embed("Test")
    finally:
        await service.aclose()
