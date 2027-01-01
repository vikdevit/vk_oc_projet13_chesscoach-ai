"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from chesscoach_api.agent.graph import build_chesscoach_graph
from chesscoach_api.api.routes import (
    agent,
    analyze,
    evaluate,
    health,
    moves,
    vector_search,
    videos,
)
from chesscoach_api.core.config import settings
from chesscoach_api.core.exceptions import register_exception_handlers
from chesscoach_api.core.rate_limit import RateLimiter
from chesscoach_api.rag.embeddings import OllamaEmbeddingService
from chesscoach_api.rag.retrieval import KnowledgeRetrievalService
from chesscoach_api.rag.vector_store import MilvusVectorStore
from chesscoach_api.services.analyzer import ChessAnalyzerService
from chesscoach_api.services.lichess import LichessService
from chesscoach_api.services.mongo_history import MongoHistoryService
from chesscoach_api.services.ollama_provider import OllamaProvider
from chesscoach_api.services.stockfish import StockfishService
from chesscoach_api.services.youtube import YouTubeService

logger = logging.getLogger(__name__)
logging.getLogger("chesscoach_api").setLevel(
    getattr(logging, settings.log_level.upper(), logging.INFO)
)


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
    app.state.knowledge_retrieval = None
    app.state.youtube_service = None
    app.state.mongo_history = None

    retrieval_service = None
    embedding_service = None
    vector_store = None

    try:
        # MongoDB history is optional: agent analysis remains available
        # even if the database cannot be reached.
        mongo_history = MongoHistoryService(settings.mongodb_uri)
        try:
            await mongo_history.connect()
            app.state.mongo_history = mongo_history
            logger.info("MongoDB analysis history initialized.")
        except Exception:
            logger.exception(
                "MongoDB unavailable. Analysis history will be disabled."
            )
            await mongo_history.close()

        analyzer = ChessAnalyzerService(
            lichess=app.state.lichess,
            stockfish=app.state.stockfish,
        )

        provider = OllamaProvider()
        app.state.ollama_provider = provider

        # Initialize RAG before building the graph.
        try:
            vector_store = MilvusVectorStore()
            embedding_service = OllamaEmbeddingService()

            retrieval_service = KnowledgeRetrievalService(
                embedding_service=embedding_service,
                vector_store=vector_store,
            )

            app.state.knowledge_retrieval = retrieval_service

            logger.info("RAG knowledge retrieval service initialized.")

        except Exception:
            logger.exception(
                "RAG initialization failed. Backend startup cannot continue without RAG."
            )

            try:
                if embedding_service is not None:
                    await embedding_service.aclose()
            except Exception:
                logger.exception("Failed to close the RAG embedding client.")
            finally:
                try:
                    if vector_store is not None:
                        vector_store.close()
                except Exception:
                    logger.exception("Failed to close the Milvus client.")

            raise

        # Initialize YouTube only when an API key is configured.
        youtube_service = None

        if settings.youtube_api_key:
            youtube_service = YouTubeService(
                api_key=settings.youtube_api_key,
                max_results=settings.youtube_max_results,
                cache_ttl=settings.youtube_cache_ttl,
                timeout=settings.youtube_timeout,
            )
            app.state.youtube_service = youtube_service
            logger.info("YouTube service initialized.")
        else:
            logger.info(
                "YouTube API key not configured. "
                "Continuing without YouTube integration."
            )

        app.state.agent_graph = build_chesscoach_graph(
            analyzer,
            provider,
            retrieval_service,
            youtube_service,
        )

        yield

    finally:
        try:
            if app.state.mongo_history is not None:
                await app.state.mongo_history.close()
        finally:
            try:
                if retrieval_service is not None:
                    await retrieval_service.aclose()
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
app.include_router(vector_search.router, prefix="/api/v1")
app.include_router(videos.router, prefix="/api/v1")
