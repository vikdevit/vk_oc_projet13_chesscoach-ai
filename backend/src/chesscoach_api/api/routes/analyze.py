import chess
from fastapi import APIRouter, HTTPException, Request

from chesscoach_api.schemas.analysis import AnalysisResponse
from chesscoach_api.services.analyzer import ChessAnalyzerService

router = APIRouter()


@router.get(
    "/analyze/{fen:path}",
    tags=["Chess"],
    response_model=AnalysisResponse,
)
async def analyze_position(
    fen: str,
    request: Request,
) -> AnalysisResponse:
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

    analyzer = ChessAnalyzerService(
        lichess=request.app.state.lichess,
        stockfish=request.app.state.stockfish,
    )

    try:
        return await analyzer.analyze(board.fen())
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Chess analysis service unavailable",
        ) from exc
