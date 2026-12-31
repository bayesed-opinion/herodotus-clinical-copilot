"""Environment-backed application configuration."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# The size of the vector column. Changing it needs a migration.
EMBEDDING_DIMENSIONS = 1536


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Herodotus Clinical Copilot API"
    app_version: str = "0.1.0"
    environment: str = Field(default="local", alias="ENVIRONMENT")
    enable_docs: bool = Field(default=True, alias="ENABLE_DOCS")
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    database_url: str = Field(
        default="postgresql+asyncpg://herodotus:herodotus@localhost:5432/herodotus",
        alias="DATABASE_URL",
    )
    jwt_secret_key: str = Field(alias="JWT_SECRET_KEY", min_length=32)
    jwt_algorithm: str = Field(default="HS256", alias="JWT_ALGORITHM")
    access_token_minutes: int = Field(default=15, alias="ACCESS_TOKEN_MINUTES")
    refresh_token_days: int = Field(default=30, alias="REFRESH_TOKEN_DAYS")
    storage_dir: str = Field(default="./storage", alias="STORAGE_DIR")
    max_upload_mb: int = Field(default=20, alias="MAX_UPLOAD_MB")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    chat_model: str = Field(default="gpt-4o-mini", alias="CHAT_MODEL")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    # Records further than this from the question (cosine distance, 0 to 2) count as not relevant.
    max_search_distance: float = Field(default=0.7, alias="MAX_SEARCH_DISTANCE")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
