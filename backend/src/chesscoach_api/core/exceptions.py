from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class ChessCoachException(Exception):
    """Base exception for ChessCoach AI."""


class ExternalServiceException(ChessCoachException):
    """Raised when an external service is unavailable."""


class InvalidPositionException(ChessCoachException):
    """Raised when a chess position is invalid."""


async def chesscoach_exception_handler(
    request: Request,
    exc: ChessCoachException,
) -> JSONResponse:
    if isinstance(exc, InvalidPositionException):
        status_code = 422
        error_code = "INVALID_POSITION"
    elif isinstance(exc, ExternalServiceException):
        status_code = 503
        error_code = "EXTERNAL_SERVICE_UNAVAILABLE"
    else:
        status_code = 500
        error_code = "INTERNAL_ERROR"

    return JSONResponse(
        status_code=status_code,
        content={
            "error": error_code,
            "message": str(exc),
            "path": request.url.path,
        },
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(
        ChessCoachException,
        chesscoach_exception_handler,
    )
