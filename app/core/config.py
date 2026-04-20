"""
Centralized application configuration using pydantic-settings.
All values are loaded from environment variables with sensible defaults.
No hardcoded secrets anywhere in the codebase.
"""

from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ────────────────────────────────────────────────────────────
    APP_NAME: str = "AI System Design Interviewer"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    # ── Server ─────────────────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1

    # ── CORS ───────────────────────────────────────────────────────────────────
    ALLOWED_ORIGINS: List[str] = ["*"]

    # ── OpenAI ─────────────────────────────────────────────────────────────────
    OPENAI_API_KEY: str = ""
    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    OPENAI_MAX_TOKENS: int = 2000
    OPENAI_TEMPERATURE: float = 0.3

    # ── RAG / FAISS ────────────────────────────────────────────────────────────
    FAISS_INDEX_PATH: str = "data/faiss_index"
    KNOWLEDGE_BASE_DIR: str = "data/knowledge_base"
    RAG_TOP_K: int = 5
    RAG_CHUNK_SIZE: int = 800
    RAG_CHUNK_OVERLAP: int = 100

    # ── Database ───────────────────────────────────────────────────────────────
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/interviews.db"

    # ── Questions ──────────────────────────────────────────────────────────────
    QUESTIONS_FILE: str = "data/questions.json"

    # ── Scoring ────────────────────────────────────────────────────────────────
    MIN_ANSWER_LENGTH: int = 50   # chars — reject trivially short answers
    MAX_SCORE: float = 10.0

    # ── Logging ────────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/app.log"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return a cached Settings singleton.
    The @lru_cache ensures we parse .env only once per process.
    """
    return Settings()


# Module-level convenience alias so callers can do:
#   from app.core.config import settings
settings: Settings = get_settings()
