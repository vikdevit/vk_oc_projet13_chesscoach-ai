import httpx

from chesscoach_api.core.config import settings
from chesscoach_api.services.llm_provider import LLMProvider


class OllamaProvider(LLMProvider):
    """Local Ollama implementation of the LLM provider interface."""

    def __init__(self) -> None:
        self.client = httpx.AsyncClient(
            base_url=settings.ollama_base_url.rstrip("/"),
            timeout=settings.ollama_timeout,
        )
        self.model = settings.ollama_model

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = await self.client.post(
            "/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "format": "json",
                "think": False,
            },
        )

        response.raise_for_status()
        data = response.json()

        content = data.get("message", {}).get("content")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ollama returned an empty response")

        return content

    async def aclose(self) -> None:
        """Close the asynchronous HTTP client."""
        await self.client.aclose()
