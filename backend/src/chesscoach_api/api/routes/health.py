from fastapi import APIRouter

from chesscoach_api.schemas.health import HealthResponse

router = APIRouter()


@router.get(
    "/healthcheck",
    tags=["Health"],
    response_model=HealthResponse,
)
async def healthcheck() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        service="chesscoach-api",
    )
