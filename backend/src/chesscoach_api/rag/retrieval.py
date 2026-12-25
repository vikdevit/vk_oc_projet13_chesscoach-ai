"""Semantic retrieval service for ChessCoach AI."""

from typing import Any

from chesscoach_api.rag.embeddings import OllamaEmbeddingService
from chesscoach_api.rag.vector_store import MilvusVectorStore


class KnowledgeRetrievalService:
    """Coordinate query embeddings and Milvus similarity searches."""

    def __init__(
        self,
        embedding_service: OllamaEmbeddingService,
        vector_store: MilvusVectorStore,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    async def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Embed a natural-language query and search the knowledge base."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must not be empty")

        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("Search limit must be an integer")

        if not 1 <= limit <= 20:
            raise ValueError("Search limit must be between 1 and 20")

        query_embedding = await self.embedding_service.embed(query.strip())

        return self.vector_store.search(
            query_embedding=query_embedding,
            limit=limit,
        )

    async def aclose(self) -> None:
        """Close both the embedding service and the vector store."""
        try:
            await self.embedding_service.aclose()
        finally:
            self.vector_store.close()
