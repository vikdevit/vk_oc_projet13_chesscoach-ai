from threading import Lock

import chess
import chess.engine

from chesscoach_api.core.config import settings


class StockfishService:
    def __init__(self) -> None:
        self.engine = chess.engine.SimpleEngine.popen_uci(settings.stockfish_path)
        self._lock = Lock()

    def evaluate(
        self,
        board: chess.Board,
        depth: int = 12,
    ) -> dict:
        if not board.is_valid():
            raise ValueError("Invalid chess position")

        with self._lock:
            result = self.engine.analyse(
                board,
                chess.engine.Limit(depth=depth),
            )

        score = result["score"].white()

        return {
            "best_move": result["pv"][0].uci() if result.get("pv") else None,
            "evaluation": score.score(),
            "mate": score.mate(),
            "depth": result["depth"],
        }

    def close(self) -> None:
        with self._lock:
            self.engine.quit()
