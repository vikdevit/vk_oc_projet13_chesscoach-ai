import httpx
from pydantic import ValidationError

from chesscoach_api.schemas.moves import MovesResponse


class LichessService:
    BASE_URL = "https://explorer.lichess.ovh/masters"
    TIMEOUT = 10.0

    def __init__(
        self,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.transport = transport

    async def get_moves(self, fen: str) -> MovesResponse:
        params = {"fen": fen}

        try:
            async with httpx.AsyncClient(
                timeout=self.TIMEOUT,
                transport=self.transport,
            ) as client:
                response = await client.get(
                    self.BASE_URL,
                    params=params,
                )
                response.raise_for_status()
                data = response.json()

        except httpx.TimeoutException as exc:
            raise RuntimeError("Lichess API request timed out") from exc

        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Lichess API returned HTTP {exc.response.status_code}"
            ) from exc

        except httpx.RequestError as exc:
            raise RuntimeError("Unable to connect to Lichess API") from exc

        except ValueError as exc:
            raise RuntimeError("Lichess API returned invalid JSON") from exc

        try:
            if not isinstance(data, dict):
                raise TypeError("Lichess response must be a JSON object")

            moves = data.get("moves", [])

            if not isinstance(moves, list):
                raise TypeError("Lichess moves field must be a list")

        except TypeError as exc:
            raise RuntimeError("Lichess API returned an unexpected response") from exc

        for move in moves:
            if isinstance(move, dict) and "averageRating" in move:
                move["average_rating"] = move.pop("averageRating")

        try:
            return MovesResponse.model_validate(data)
        except ValidationError as exc:
            raise RuntimeError("Lichess API returned an unexpected response") from exc
