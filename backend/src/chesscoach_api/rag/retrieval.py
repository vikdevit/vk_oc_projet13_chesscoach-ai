
"""Semantic retrieval service for ChessCoach AI."""

import logging
from typing import Any

from chesscoach_api.rag.embeddings import OllamaEmbeddingService
from chesscoach_api.rag.vector_store import MilvusVectorStore

logger = logging.getLogger(__name__)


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

        logger.info(
            "RAG PROOF: embedding query and querying Milvus (limit=%d): %s",
            limit,
            query.strip()[:300],
        )

        query_embedding = await self.embedding_service.embed(query.strip())

        results = self.vector_store.search(
            query_embedding=query_embedding,
            limit=limit,
        )

        logger.info(
            "RAG PROOF: Milvus search completed; documents retrieved=%d; titles=%s",
            len(results),
            [item.get("title", "untitled") for item in results],
        )

        return results

    async def aclose(self) -> None:
        """Close both the embedding service and the vector store."""
        try:
            await self.embedding_service.aclose()
        finally:
            self.vector_store.close()

