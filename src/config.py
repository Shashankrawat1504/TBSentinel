"""
TBSentinel — Global application settings.

All configuration is read from environment variables and/or a ``.env`` file.
Values here are the local-development defaults; override them in production
via environment variables or a ``.env`` file (never commit secrets).

Priority (highest wins):
  1. Environment variables
  2. .env file
  3. defaults below

Usage::

    from src.config import get_settings
    settings = get_settings()
    db_url = settings.database_url
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",          # ignore unknown env vars (e.g. TBSENTINEL_API_HOST)
        case_sensitive=False,
    )

    # ------------------------------------------------------------------
    # Database (PostgreSQL via asyncpg)
    # ------------------------------------------------------------------
    database_url: str = (
        "postgresql+asyncpg://tbsentinel:tbsentinel@localhost:5432/tbsentinel"
    )

    # ------------------------------------------------------------------
    # MinIO object storage
    # ------------------------------------------------------------------
    minio_endpoint: str = "localhost:9000"
    minio_public_endpoint: str | None = None
    minio_access_key: str = "tbsentinel"
    minio_secret_key: str = "tbsentinel_secret"
    minio_bucket_images: str = "cxr-images"
    minio_bucket_gradcam: str = "gradcam-outputs"
    minio_secure: bool = False
    # Presigned URL lifetime (seconds)
    minio_presign_expires: int = 3600

    # ------------------------------------------------------------------
    # JWT authentication
    # ------------------------------------------------------------------
    # IMPORTANT: replace with `openssl rand -hex 32` output in production
    secret_key: str = "change-me-in-production-use-openssl-rand-hex-32!!"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    refresh_token_expire_days: int = 7

    # ------------------------------------------------------------------
    # CORS (comma-separated list of allowed origins)
    # ------------------------------------------------------------------
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    # ------------------------------------------------------------------
    # Application metadata
    # ------------------------------------------------------------------
    app_name: str = "TBSentinel API"
    app_version: str = "2.0.0"
    environment: str = "development"    # development | staging | production

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_development(self) -> bool:
        return self.environment == "development"


@lru_cache
def get_settings() -> Settings:
    """Return the cached Settings singleton.

    ``@lru_cache`` ensures the ``.env`` file is read only once, and that
    every module gets the same object (safe to compare by identity).
    """
    return Settings()

