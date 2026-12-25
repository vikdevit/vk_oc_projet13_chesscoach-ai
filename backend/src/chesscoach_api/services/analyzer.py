import chess

from chesscoach_api.schemas.analysis import AnalysisResponse
from chesscoach_api.services.lichess import LichessService
from chesscoach_api.services.stockfish import StockfishService


class ChessAnalyzerService:
    def __init__(
        self,
        lichess: LichessService,
        stockfish: StockfishService,
    ) -> None:
        self.lichess = lichess
        self.stockfish = stockfish

    async def analyze(self, fen: str) -> AnalysisResponse:
        board = chess.Board(fen)

        if not board.is_valid():
            raise ValueError("Invalid chess position")

        normalized_fen = board.fen()

        theoretical_moves = None

        # Lichess is supplementary: Stockfish remains available
        # when the external API is temporarily unavailable.
        try:
            theoretical_moves = await self.lichess.get_moves(normalized_fen)
        except RuntimeError:
            theoretical_moves = None

        if theoretical_moves is not None and theoretical_moves.moves:
            return AnalysisResponse(
                fen=normalized_fen,
                status="theoretical_moves_found",
                theoretical_moves=theoretical_moves,
                stockfish_evaluation=None,
            )

        try:
            evaluation = self.stockfish.evaluate(board, depth=12)
        except (chess.engine.EngineError, OSError) as exc:
            raise RuntimeError("Stockfish evaluation failed") from exc

        return AnalysisResponse(
            fen=normalized_fen,
            status="no_theoretical_moves",
            theoretical_moves=theoretical_moves,
            stockfish_evaluation=evaluation,
        )
