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
        output_schema = {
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

        response = await self.client.post(
            "/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                "stream": False,
                "format": output_schema,
                "think": False,
                "options": {
                    "num_predict": 1024,
                    "temperature": 0.2,
                },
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
