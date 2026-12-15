import chess
from fastapi import APIRouter, HTTPException, Request

from chesscoach_api.schemas.evaluation import EvaluationResponse

router = APIRouter()


@router.get(
    "/evaluate/{fen:path}",
    tags=["Chess"],
    response_model=EvaluationResponse,
)
def evaluate_position(
    fen: str,
    request: Request,
) -> EvaluationResponse:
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

    stockfish = request.app.state.stockfish

    try:
        result = stockfish.evaluate(board, depth=12)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Stockfish evaluation failed",
        ) from exc

    return EvaluationResponse(**result)
