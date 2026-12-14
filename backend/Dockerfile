FROM ghcr.io/astral-sh/uv:0.10.12 AS uv

FROM python:3.12-slim

WORKDIR /app

# Installer uv
COPY --from=uv /uv /uvx /bin/

# Copier les fichiers de dépendances
COPY pyproject.toml uv.lock ./

# Installer les dépendances sans les outils de développement
RUN uv sync --frozen --no-dev

# Copier le code source
COPY src/ ./src/

# Exposer le port de l'API
EXPOSE 8000

# Démarrer FastAPI
CMD ["uv", "run", "--no-sync", "uvicorn", "chesscoach_api.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
