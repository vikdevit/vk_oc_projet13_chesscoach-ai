# Image Python
FROM python:3.12.13-slim

WORKDIR /app

# Configuration Python et uv
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Installer uv
COPY --from=ghcr.io/astral-sh/uv:0.10.12 /uv /uvx /bin/

# Installer Stockfish
RUN apt-get update \
    && apt-get install -y --no-install-recommends stockfish \
    && rm -rf /var/lib/apt/lists/*

# Installer les dépendances Python
COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --no-dev --no-install-project

# Copier le code de l'application
COPY src/ ./src/

# API FastAPI
EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "chesscoach_api.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]

