from contextlib import asynccontextmanager

from fastapi import FastAPI

from chesscoach_api.agent.graph import build_chesscoach_graph
from chesscoach_api.api.routes import (
    agent,
    analyze,
    evaluate,
    health,
    moves,
)
from chesscoach_api.core.config import settings
from chesscoach_api.core.exceptions import register_exception_handlers
from chesscoach_api.core.rate_limit import RateLimiter
from chesscoach_api.services.analyzer import ChessAnalyzerService
from chesscoach_api.services.lichess import LichessService
from chesscoach_api.services.ollama_provider import OllamaProvider
from chesscoach_api.services.stockfish import StockfishService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.stockfish = StockfishService()
    app.state.lichess = LichessService()
    app.state.rate_limiter = RateLimiter(
        max_requests=30,
        window_seconds=60,
    )

    app.state.agent_graph = None
    app.state.ollama_provider = None

    try:
        analyzer = ChessAnalyzerService(
            lichess=app.state.lichess,
            stockfish=app.state.stockfish,
        )

        provider = OllamaProvider()
        app.state.ollama_provider = provider

        app.state.agent_graph = build_chesscoach_graph(
            analyzer,
            provider,
        )

        yield

    finally:
        try:
            if app.state.ollama_provider is not None:
                await app.state.ollama_provider.aclose()
        finally:
            app.state.stockfish.close()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="AI-powered chess opening assistant",
    lifespan=lifespan,
)

register_exception_handlers(app)

app.include_router(health.router, prefix="/api/v1")
app.include_router(moves.router, prefix="/api/v1")
app.include_router(evaluate.router, prefix="/api/v1")
app.include_router(analyze.router, prefix="/api/v1")
app.include_router(agent.router, prefix="/api/v1")
