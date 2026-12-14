from fastapi import FastAPI

app = FastAPI(
    title="ChessCoach AI API",
    description="AI-powered chess opening assistant",
    version="0.1.0",
)


@app.get("/", tags=["General"])
async def root() -> dict[str, str]:
    return {
        "application": "ChessCoach AI",
        "status": "running",
    }


@app.get("/api/v1/healthcheck", tags=["Health"])
async def healthcheck() -> dict[str, str]:
    return {
        "status": "healthy",
        "service": "chesscoach-api",
    }
