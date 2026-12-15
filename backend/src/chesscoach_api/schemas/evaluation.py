from pydantic import BaseModel, Field


class EvaluationResponse(BaseModel):
    best_move: str | None = Field(description="Best move in UCI notation")
    evaluation: int | None = Field(
        description="Position evaluation in centipawns from White's perspective"
    )
    mate: int | None = Field(
        description="Number of moves until checkmate, if applicable"
    )
    depth: int = Field(description="Stockfish analysis depth")
