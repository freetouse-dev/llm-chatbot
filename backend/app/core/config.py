from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "LLM Memory Learning Chatbot"
    app_env: str = "development"
    debug: bool = True
    api_v1_prefix: str = "/api"
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/chatbot_db"
    test_database_url: str = (
        "postgresql+psycopg://postgres:postgres@localhost:5432/chatbot_test_db"
    )

    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dim: int = 768

    @field_validator("database_url", "test_database_url")
    @classmethod
    def validate_postgres_url(cls, value: str) -> str:
        """Ensure configured database URLs strictly use PostgreSQL."""
        normalized = value.strip().lower()
        if not normalized.startswith("postgresql"):
            raise ValueError("Only PostgreSQL database URLs are supported.")
        return value


@lru_cache
def get_settings() -> Settings:
    """Create and cache a single Settings instance."""
    return Settings()


settings = get_settings()

__all__ = ["settings"]
