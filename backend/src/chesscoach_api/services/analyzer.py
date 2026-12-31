import chess
import chess.engine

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

        # Lichess fournit les coups théoriques lorsqu'ils sont disponibles.
        try:
            theoretical_moves = await self.lichess.get_moves(normalized_fen)
        except RuntimeError:
            theoretical_moves = None

        if theoretical_moves is not None and not theoretical_moves.moves:
            theoretical_moves = None

        # Stockfish évalue systématiquement la position,
        # même lorsque Lichess a trouvé des coups théoriques.
        try:
            evaluation = self.stockfish.evaluate(board, depth=12)
        except (chess.engine.EngineError, OSError) as exc:
            raise RuntimeError("Stockfish evaluation failed") from exc

        status = (
            "theoretical_moves_found"
            if theoretical_moves is not None
            else "no_theoretical_moves"
        )

        return AnalysisResponse(
            fen=normalized_fen,
            status=status,
            theoretical_moves=theoretical_moves,
            stockfish_evaluation=evaluation,
        )
