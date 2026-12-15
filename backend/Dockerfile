
# Version de uv figée
FROM ghcr.io/astral-sh/uv:0.10.12 AS uv

# Version Python figée
FROM python:3.12.13-slim

WORKDIR /app

# Configuration uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# Installer uv
COPY --from=uv /uv /uvx /bin/

# Installer Stockfish dans le conteneur
RUN apt-get update \
    && apt-get install -y --no-install-recommends stockfish \
    && rm -rf /var/lib/apt/lists/*

# Copier les fichiers de dépendances
COPY pyproject.toml uv.lock ./

# Installer les dépendances sans installer le package applicatif
RUN uv sync --frozen --no-dev --no-install-project

# Copier le code source
COPY src/ ./src/

# Port de l'API
EXPOSE 8000

# Démarrer FastAPI
CMD ["uv", "run", "--no-sync", "uvicorn", "chesscoach_api.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
