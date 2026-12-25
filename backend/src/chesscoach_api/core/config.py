from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ChessCoach AI API"
    app_version: str = "0.1.0"
    app_env: str = "development"
    log_level: str = "info"
    stockfish_path: str = "/usr/games/stockfish"

    # Ollama: modèle de génération des explications pédagogiques
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:8b"
    ollama_timeout: float = 120.0

    # Ollama: modèle dédié à la génération des embeddings RAG
    ollama_embedding_model: str = "qwen3-embedding:0.6b"
    ollama_embedding_dimension: int = 1024

    # Milvus: stockage vectoriel des connaissances
    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_token: str = ""

    # MongoDB: historique persistant des analyses
    mongodb_uri: str = "mongodb://127.0.0.1:27017"
    
    # YouTube Data API v3
    youtube_api_key: str = ""
    youtube_max_results: int = 5
    youtube_cache_ttl: int = 600
    youtube_timeout: float = 10.0

    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parents[4] / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
