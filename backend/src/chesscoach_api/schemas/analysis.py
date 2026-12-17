from pydantic import BaseModel, Field

from chesscoach_api.schemas.evaluation import EvaluationResponse
from chesscoach_api.schemas.moves import MovesResponse


class AnalysisResponse(BaseModel):
    fen: str = Field(description="Analyzed chess position in FEN notation")
    status: str = Field(
        description="Analysis result: theoretical_moves_found or no_theoretical_moves"
    )
    theoretical_moves: MovesResponse | None = Field(
        default=None,
        description="Theoretical moves returned by Lichess, if available",
    )
    stockfish_evaluation: EvaluationResponse | None = Field(
        default=None,
        description="Stockfish evaluation when Lichess has no theoretical moves",
    )
