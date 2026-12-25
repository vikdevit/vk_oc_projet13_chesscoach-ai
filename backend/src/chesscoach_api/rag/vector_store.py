"""Milvus vector storage for ChessCoach AI knowledge."""

import math
from typing import Any

from pymilvus import DataType, MilvusClient

from chesscoach_api.core.config import settings


class MilvusVectorStore:
    """Store and retrieve chess knowledge embeddings."""

    COLLECTION_NAME = "chesscoach_knowledge"
    MAX_CONTENT_LENGTH = 8192
    MAX_TITLE_LENGTH = 512
    MAX_SOURCE_LENGTH = 2048

    def __init__(self) -> None:
        self.client = MilvusClient(
            uri=settings.milvus_uri,
            token=settings.milvus_token or None,
        )
        self.dimension = settings.ollama_embedding_dimension

    def create_collection(self) -> None:
        """Create the knowledge collection if it does not exist."""
        if self.client.has_collection(self.COLLECTION_NAME):
            return

        schema = self.client.create_schema(
            auto_id=True,
            enable_dynamic_field=False,
        )

        schema.add_field(
            field_name="id",
            datatype=DataType.INT64,
            is_primary=True,
        )
        schema.add_field(
            field_name="embedding",
            datatype=DataType.FLOAT_VECTOR,
            dim=self.dimension,
        )
        schema.add_field(
            field_name="content",
            datatype=DataType.VARCHAR,
            max_length=self.MAX_CONTENT_LENGTH,
        )
        schema.add_field(
            field_name="title",
            datatype=DataType.VARCHAR,
            max_length=self.MAX_TITLE_LENGTH,
        )
        schema.add_field(
            field_name="source",
            datatype=DataType.VARCHAR,
            max_length=self.MAX_SOURCE_LENGTH,
        )
        schema.add_field(
            field_name="chunk_index",
            datatype=DataType.INT64,
        )

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )

        self.client.create_collection(
            collection_name=self.COLLECTION_NAME,
            schema=schema,
            index_params=index_params,
        )

    def insert_chunks(self, chunks: list[dict[str, Any]]) -> int:
        """Insert validated embedded document chunks."""
        if not chunks:
            return 0

        validated_chunks = []

        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise TypeError("Each chunk must be a dictionary")

            required_fields = {
                "embedding",
                "content",
                "title",
                "source",
                "chunk_index",
            }

            if not required_fields.issubset(chunk):
                raise ValueError("Chunk is missing required fields")

            embedding = chunk["embedding"]

            if not isinstance(embedding, list):
                raise TypeError("Embedding must be a list")

            if len(embedding) != self.dimension:
                raise ValueError(
                    f"Expected {self.dimension} dimensions, got {len(embedding)}"
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in embedding
            ):
                raise ValueError("Embedding contains invalid numeric values")

            for field, max_length in (
                ("content", self.MAX_CONTENT_LENGTH),
                ("title", self.MAX_TITLE_LENGTH),
                ("source", self.MAX_SOURCE_LENGTH),
            ):
                value = chunk[field]

                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{field} must not be empty")

                if len(value.encode("utf-8")) > max_length:
                    raise ValueError(f"{field} exceeds {max_length} bytes")

            if (
                not isinstance(chunk["chunk_index"], int)
                or isinstance(chunk["chunk_index"], bool)
                or chunk["chunk_index"] < 0
            ):
                raise ValueError("chunk_index must be a non-negative integer")

            validated_chunks.append(
                {
                    "embedding": [float(value) for value in embedding],
                    "content": chunk["content"],
                    "title": chunk["title"],
                    "source": chunk["source"],
                    "chunk_index": chunk["chunk_index"],
                }
            )

        self.client.insert(
            collection_name=self.COLLECTION_NAME,
            data=validated_chunks,
        )

        return len(validated_chunks)

    def search(
        self,
        query_embedding: list[float],
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve the most similar knowledge chunks."""
        if not isinstance(query_embedding, list):
            raise TypeError("Query embedding must be a list")

        if len(query_embedding) != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} dimensions, got {len(query_embedding)}"
            )

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in query_embedding
        ):
            raise ValueError("Query embedding contains invalid numeric values")

        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("limit must be an integer")

        if not 1 <= limit <= 20:
            raise ValueError("limit must be between 1 and 20")

        if not self.client.has_collection(self.COLLECTION_NAME):
            return []

        results = self.client.search(
            collection_name=self.COLLECTION_NAME,
            data=[[float(value) for value in query_embedding]],
            limit=limit,
            output_fields=[
                "content",
                "title",
                "source",
                "chunk_index",
            ],
            search_params={"metric_type": "COSINE"},
        )

        return results[0] if results else []

    def close(self) -> None:
        """Close the Milvus client."""
        self.client.close()
