from pydantic import BaseModel, Field


class PiecePosition(BaseModel):
    color: str = Field(description="Piece color: blancs or noirs")
    piece: str = Field(description="Piece type in French")
    square: str = Field(description="Board square, for example e4")


class PositionContextResponse(BaseModel):
    fen: str = Field(description="Validated chess position in FEN notation")
    pieces: list[PiecePosition] = Field(
        description="Exact pieces and their squares, computed by python-chess",
    )
    side_to_move: str = Field(
        description="Color whose turn it is: blancs or noirs",
    )
    is_check: bool = Field(
        description="Whether the side to move is in check",
    )
    is_checkmate: bool = Field(
        description="Whether the position is checkmate",
    )
    is_stalemate: bool = Field(
        description="Whether the position is stalemate",
    )
    legal_moves: list[str] = Field(
        description="All legal moves in UCI notation",
    )
    legal_moves_count: int = Field(
        ge=0,
        description="Number of legal moves",
    )
