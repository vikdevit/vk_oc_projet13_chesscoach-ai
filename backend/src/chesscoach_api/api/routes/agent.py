import chess
from fastapi import APIRouter, HTTPException, Request

from chesscoach_api.schemas.agent import AgentRequest, AgentResponse
from chesscoach_api.schemas.analysis import AnalysisResponse
from chesscoach_api.schemas.position import PositionContextResponse
from chesscoach_api.services.position_context import build_position_context

router = APIRouter()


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
    client_id = request.client.host if request.client is not None else "unknown"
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
            }
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="AI agent execution failed",
        ) from exc

    if result.get("errors"):
        raise HTTPException(
            status_code=503,
            detail="AI agent could not complete the request",
        )

    # Validate and format the objective chess analysis.
    try:
        analysis = AnalysisResponse.model_validate(result["analysis"])

        return AgentResponse(
            fen=board.fen(),
            position=PositionContextResponse.model_validate(position_context),
            analysis=analysis,
            explanation=result["response"],
            key_ideas=result["key_ideas"],
            recommendations=result["recommendations"],
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Invalid AI agent response",
        ) from exc
