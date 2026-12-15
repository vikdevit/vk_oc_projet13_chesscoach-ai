import chess
from fastapi import APIRouter, HTTPException, Request

from chesscoach_api.schemas.moves import MovesResponse

router = APIRouter()


@router.get(
    "/moves/{fen:path}",
    tags=["Chess"],
    response_model=MovesResponse,
)
async def get_theoretical_moves(
    fen: str,
    request: Request,
) -> MovesResponse:
    try:
        board = chess.Board(fen)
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

    client_id = request.client.host if request.client is not None else "unknown"

    rate_limiter = request.app.state.rate_limiter

    if not rate_limiter.is_allowed(client_id):
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please try again later.",
        )

    lichess = request.app.state.lichess

    try:
        return await lichess.get_moves(board.fen())
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Lichess service unavailable",
        ) from exc
