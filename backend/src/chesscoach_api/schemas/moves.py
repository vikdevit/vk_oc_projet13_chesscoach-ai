from pydantic import BaseModel, Field


class OpeningInfo(BaseModel):
    eco: str | None = None
    name: str | None = None


class MoveInfo(BaseModel):
    uci: str
    san: str
    average_rating: int | None = None
    white: int
    draws: int
    black: int
    opening: OpeningInfo | None = None


class MovesResponse(BaseModel):
    white: int = Field(description="Total wins by White")
    draws: int = Field(description="Total drawn games")
    black: int = Field(description="Total wins by Black")
    moves: list[MoveInfo]
    opening: OpeningInfo | None = None
