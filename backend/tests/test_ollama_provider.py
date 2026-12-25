from unittest.mock import AsyncMock, patch

import httpx
import pytest

from chesscoach_api.core.config import settings
from chesscoach_api.services.ollama_provider import OllamaProvider


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "key_ideas": {
            "type": "array",
            "items": {"type": "string"},
        },
        "recommendations": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": [
        "explanation",
        "key_ideas",
        "recommendations",
    ],
    "additionalProperties": False,
}


@pytest.mark.asyncio
async def test_ollama_provider_generate_and_close():
    expected_content = (
        '{"explanation":"Le coup développe le fou.",'
        '"key_ideas":["Développement"],'
        '"recommendations":["Contrôler le centre"]}'
    )

    fake_response = httpx.Response(
        200,
        json={
            "message": {
                "role": "assistant",
                "content": expected_content,
            }
        },
        request=httpx.Request(
            "POST",
            f"{settings.ollama_base_url}/api/chat",
        ),
    )

    fake_client = AsyncMock()
    fake_client.post.return_value = fake_response

    with patch(
        "chesscoach_api.services.ollama_provider.httpx.AsyncClient",
        return_value=fake_client,
    ) as mock_client:
        provider = OllamaProvider()

        result = await provider.generate(
            "Tu es ChessCoach AI.",
            "Explique le coup e2e4.",
        )

        await provider.aclose()

    mock_client.assert_called_once_with(
        base_url=settings.ollama_base_url,
        timeout=settings.ollama_timeout,
    )

    fake_client.post.assert_awaited_once_with(
        "/api/chat",
        json={
            "model": settings.ollama_model,
            "messages": [
                {
                    "role": "system",
                    "content": "Tu es ChessCoach AI.",
                },
                {
                    "role": "user",
                    "content": "Explique le coup e2e4.",
                },
            ],
            "stream": False,
            "format": OUTPUT_SCHEMA,
            "think": False,
            "options": {
                "num_predict": 512,
                "temperature": 0.2,
            },
        },
    )

    fake_client.aclose.assert_awaited_once()
    assert result == expected_content


@pytest.mark.asyncio
async def test_ollama_provider_raises_on_http_error():
    fake_response = httpx.Response(
        500,
        request=httpx.Request(
            "POST",
            f"{settings.ollama_base_url}/api/chat",
        ),
    )

    fake_client = AsyncMock()
    fake_client.post.return_value = fake_response

    with patch(
        "chesscoach_api.services.ollama_provider.httpx.AsyncClient",
        return_value=fake_client,
    ):
        provider = OllamaProvider()

        try:
            with pytest.raises(httpx.HTTPStatusError):
                await provider.generate("System", "Question")
        finally:
            await provider.aclose()


@pytest.mark.asyncio
async def test_ollama_provider_rejects_empty_response():
    fake_response = httpx.Response(
        200,
        json={
            "message": {
                "role": "assistant",
                "content": "",
            }
        },
        request=httpx.Request(
            "POST",
            f"{settings.ollama_base_url}/api/chat",
        ),
    )

    fake_client = AsyncMock()
    fake_client.post.return_value = fake_response

    with patch(
        "chesscoach_api.services.ollama_provider.httpx.AsyncClient",
        return_value=fake_client,
    ):
        provider = OllamaProvider()

        try:
            with pytest.raises(
                ValueError,
                match="Ollama returned an empty response",
            ):
                await provider.generate("System", "Question")
        finally:
            await provider.aclose()
