"""Semantic knowledge search API."""

from fastapi import APIRouter, HTTPException, Request

from chesscoach_api.schemas.vector_search import (
    VectorSearchRequest,
    VectorSearchResponse,
    VectorSearchResult,
)

router = APIRouter()


@router.post(
    "/vector-search",
    tags=["RAG"],
    response_model=VectorSearchResponse,
)
async def vector_search(
    payload: VectorSearchRequest,
    request: Request,
) -> VectorSearchResponse:
    """Search the chess knowledge base using semantic similarity."""

    retrieval_service = getattr(
        request.app.state,
        "knowledge_retrieval",
        None,
    )

    if retrieval_service is None:
        raise HTTPException(
            status_code=503,
            detail="Knowledge retrieval service is unavailable",
        )

    try:
        raw_results = await retrieval_service.search(
            query=payload.query,
            limit=payload.limit,
        )

        results = []

        for item in raw_results:
            entity = item.get("entity", {})
            results.append(
                VectorSearchResult(
                    content=entity["content"],
                    title=entity["title"],
                    source=entity["source"],
                    chunk_index=entity["chunk_index"],
                    score=float(item["distance"]),
                )
            )

        return VectorSearchResponse(
            query=payload.query,
            results=results,
            total=len(results),
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Knowledge search failed",
        ) from exc
