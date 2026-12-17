import httpx
import pytest

from chesscoach_api.schemas.moves import MovesResponse
from chesscoach_api.services.lichess import LichessService

VALID_RESPONSE = {
    "white": 100,
    "draws": 50,
    "black": 75,
    "moves": [
        {
            "uci": "e2e4",
            "san": "e4",
            "averageRating": 2390,
            "white": 60,
            "draws": 30,
            "black": 40,
            "opening": {
                "eco": "B00",
                "name": "King's Pawn Game",
            },
        }
    ],
}


@pytest.mark.anyio
async def test_get_moves_returns_validated_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=VALID_RESPONSE)

    transport = httpx.MockTransport(handler)
    service = LichessService(transport=transport)

    result = await service.get_moves("initial-fen")

    assert isinstance(result, MovesResponse)
    assert result.moves[0].san == "e4"
    assert result.moves[0].average_rating == 2390


@pytest.mark.anyio
async def test_get_moves_handles_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    service = LichessService(transport=httpx.MockTransport(handler))

    with pytest.raises(RuntimeError, match="HTTP 503"):
        await service.get_moves("initial-fen")


@pytest.mark.anyio
async def test_get_moves_handles_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Request timed out")

    service = LichessService(transport=httpx.MockTransport(handler))

    with pytest.raises(RuntimeError, match="timed out"):
        await service.get_moves("initial-fen")


@pytest.mark.anyio
async def test_get_moves_handles_invalid_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"not-valid-json",
        )

    service = LichessService(transport=httpx.MockTransport(handler))

    with pytest.raises(RuntimeError, match="invalid JSON"):
        await service.get_moves("initial-fen")


@pytest.mark.anyio
async def test_get_moves_handles_unexpected_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "data"})

    service = LichessService(transport=httpx.MockTransport(handler))

    with pytest.raises(
        RuntimeError,
        match="unexpected response",
    ):
        await service.get_moves("initial-fen")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "payload",
    [
        [],
        {
            "white": 0,
            "draws": 0,
            "black": 0,
            "moves": "not-a-list",
        },
    ],
)
async def test_get_moves_handles_malformed_response_structure(payload) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    service = LichessService(transport=httpx.MockTransport(handler))

    with pytest.raises(
        RuntimeError,
        match="unexpected response",
    ):
        await service.get_moves("initial-fen")
