"""Embedding generation using the local Ollama embedding model."""

import math

import httpx

from chesscoach_api.core.config import settings


class OllamaEmbeddingService:
    """Generate text embeddings through the Ollama API."""

    def __init__(self) -> None:
        self.client = httpx.AsyncClient(
            base_url=settings.ollama_base_url.rstrip("/"),
            timeout=settings.ollama_timeout,
        )
        self.model = settings.ollama_embedding_model
        self.dimension = settings.ollama_embedding_dimension

    async def embed(self, text: str) -> list[float]:
        """Generate a validated embedding for one text."""
        if not text or not text.strip():
            raise ValueError("Text must not be empty")

        response = await self.client.post(
            "/api/embed",
            json={
                "model": self.model,
                "input": text,
            },
        )
        response.raise_for_status()

        data = response.json()
        embeddings = data.get("embeddings")

        if not isinstance(embeddings, list) or not embeddings:
            raise ValueError("Ollama returned no embeddings")

        vector = embeddings[0]

        if not isinstance(vector, list):
            raise TypeError("Ollama returned an invalid embedding type")

        if len(vector) != self.dimension:
            raise ValueError(f"Expected {self.dimension} dimensions, got {len(vector)}")

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in vector
        ):
            raise ValueError("Embedding contains invalid numeric values")

        return [float(value) for value in vector]

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        await self.client.aclose()
