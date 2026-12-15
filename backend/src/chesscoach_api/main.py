from fastapi import FastAPI

from chesscoach_api.api.routes import health
from chesscoach_api.core.config import settings
from chesscoach_api.core.exceptions import register_exception_handlers

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="AI-powered chess opening assistant",
)

register_exception_handlers(app)

app.include_router(
    health.router,
    prefix="/api/v1",
)
