"""Pydantic schemas for semantic knowledge search."""

from pydantic import BaseModel, Field


class VectorSearchRequest(BaseModel):
    """Input payload for a semantic search."""

    query: str = Field(
        min_length=1,
        max_length=2000,
        description="Natural-language question about chess openings",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of relevant knowledge chunks to return",
    )


class VectorSearchResult(BaseModel):
    """One retrieved knowledge chunk."""

    content: str
    title: str
    source: str
    chunk_index: int = Field(ge=0)
    score: float


class VectorSearchResponse(BaseModel):
    """Semantic search response."""

    query: str
    results: list[VectorSearchResult]
    total: int = Field(ge=0)
