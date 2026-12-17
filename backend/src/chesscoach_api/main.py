from contextlib import asynccontextmanager

from fastapi import FastAPI

from chesscoach_api.api.routes import analyze, evaluate, health, moves
from chesscoach_api.core.config import settings
from chesscoach_api.core.exceptions import register_exception_handlers
from chesscoach_api.core.rate_limit import RateLimiter
from chesscoach_api.services.lichess import LichessService
from chesscoach_api.services.stockfish import StockfishService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.stockfish = StockfishService()
    app.state.lichess = LichessService()
    app.state.rate_limiter = RateLimiter(
        max_requests=30,
        window_seconds=60,
    )

    try:
        yield
    finally:
        app.state.stockfish.close()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="AI-powered chess opening assistant",
    lifespan=lifespan,
)

register_exception_handlers(app)

app.include_router(
    health.router,
    prefix="/api/v1",
)

app.include_router(
    moves.router,
    prefix="/api/v1",
)

app.include_router(
    evaluate.router,
    prefix="/api/v1",
)

app.include_router(
    analyze.router,
    prefix="/api/v1",
)
