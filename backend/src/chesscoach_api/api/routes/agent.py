"""ChessCoach AI agent API route."""

import logging

import chess
from fastapi import APIRouter, HTTPException, Request

from chesscoach_api.schemas.agent import AgentRequest, AgentResponse
from chesscoach_api.schemas.analysis import AnalysisResponse
from chesscoach_api.schemas.position import PositionContextResponse
from chesscoach_api.services.position_context import build_position_context

logger = logging.getLogger(__name__)

router = APIRouter()


def validate_move_history(
    move_history: list[str],
    expected_board: chess.Board,
) -> None:
    """Ensure SAN history leads to the supplied chess position."""
    if not move_history:
        return

    replayed_board = chess.Board()

    try:
        for san_move in move_history:
            replayed_board.push_san(san_move)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid SAN move history: {san_move}",
        ) from exc

    if replayed_board.fen() != expected_board.fen():
        raise HTTPException(
            status_code=422,
            detail="Move history does not match the supplied FEN",
        )


@router.post(
    "/agent",
    tags=["Agent"],
    response_model=AgentResponse,
)
async def run_agent(
    payload: AgentRequest,
    request: Request,
) -> AgentResponse:
    """Run the ChessCoach AI LangGraph workflow."""

    # Validate the chess position.
    try:
        board = chess.Board(payload.fen)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid FEN notation",
        ) from exc

    if not board.is_valid():
        raise HTTPException(
            status_code=422,
            detail="Invalid chess position",
        )

    validate_move_history(payload.move_history, board)

    # Build authoritative position facts independently of the LLM.
    position_context = build_position_context(board.fen())

    # Check that the agent graph is configured.
    graph = getattr(request.app.state, "agent_graph", None)

    if graph is None:
        raise HTTPException(
            status_code=503,
            detail="AI agent unavailable: local Ollama provider is not configured",
        )

    # Apply the existing rate limiter.
    client_id = (
        request.client.host
        if request.client is not None
        else "unknown"
    )
    rate_limiter = request.app.state.rate_limiter

    if not rate_limiter.is_allowed(client_id):
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please try again later.",
        )

    # Execute the LangGraph workflow.
    try:
        result = await graph.ainvoke(
            {
                "fen": board.fen(),
                "question": payload.question,
                "move_history": payload.move_history,
            }
        )
    except Exception as exc:
        logger.exception("LangGraph execution failed")
        raise HTTPException(
            status_code=503,
            detail="AI agent execution failed",
        ) from exc

    if result.get("errors"):
        logger.error(
            "LangGraph returned errors: %s",
            result.get("errors"),
        )
        raise HTTPException(
            status_code=503,
            detail="AI agent could not complete the request",
        )

    # Validate and format the objective chess analysis.
    try:
        analysis = AnalysisResponse.model_validate(result["analysis"])

        response = AgentResponse(
            fen=board.fen(),
            position=PositionContextResponse.model_validate(position_context),
            analysis=analysis,
            explanation=result["response"],
            key_ideas=result["key_ideas"],
            recommendations=result["recommendations"],
            videos=result.get("videos", []),
            knowledge_sources=[
                {
                    "title": (item.get("entity") or item).get("title") or "Document pédagogique",
                    "source": (item.get("entity") or item).get("source") or "Source non renseignée",
                }
                for item in result.get("knowledge", [])
                if isinstance(item, dict)
            ],
        )

        # Persist successful analyses without making MongoDB a prerequisite
        # for returning the agent response.
        history_service = getattr(
            request.app.state,
            "mongo_history",
            None,
        )
        if history_service is not None:
            try:
                await history_service.save_analysis(
                    fen=board.fen(),
                    question=payload.question,
                    response=response.model_dump(mode="json"),
                )
            except Exception:
                logger.exception(
                    "Could not persist the completed analysis in MongoDB."
                )

        return response
    except (KeyError, ValueError, TypeError) as exc:
        logger.exception("Invalid AI agent response")
        raise HTTPException(
            status_code=503,
            detail="Invalid AI agent response",
        ) from exc


@router.get(
    "/agent/history",
    tags=["Agent"],
)
async def get_agent_history(
    request: Request,
    limit: int = 20,
) -> list[dict]:
    """Retrieve recent analyses stored in MongoDB."""

    if not 1 <= limit <= 100:
        raise HTTPException(
            status_code=422,
            detail="Limit must be between 1 and 100",
        )

    history_service = getattr(
        request.app.state,
        "mongo_history",
        None,
    )

    if history_service is None:
        raise HTTPException(
            status_code=503,
            detail="Analysis history is currently unavailable",
        )

    try:
        return await history_service.get_recent_analyses(limit=limit)
    except Exception as exc:
        logger.exception("Could not retrieve analysis history from MongoDB")
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve analysis history",
        ) from exc
