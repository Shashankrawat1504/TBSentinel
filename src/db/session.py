"""Async database session factory.

All database access goes through ``get_session`` — a FastAPI dependency that
yields an ``AsyncSession``, commits on success, and rolls back on any
uncaught exception.

The engine is created once at module-import time (safe: ``create_async_engine``
does not open a connection until the first query).

Pool settings:
    pool_size=10, max_overflow=20  →  up to 30 concurrent DB connections.
    pool_pre_ping=True             →  stale connections are detected before use.

These are reasonable defaults for a single-host deployment. Tune or switch to
``NullPool`` if running many stateless containers behind a load-balancer.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlmodel import SQLModel

from src.config import get_settings

settings = get_settings()

engine = create_async_engine(
    settings.database_url,
    echo=settings.is_development,   # SQL logging in dev only
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
    pool_recycle=1800,              # recycle connections after 30 min
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,         # objects remain usable after commit
    autoflush=False,
)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency — yields a committed-or-rolled-back ``AsyncSession``."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def create_db_tables() -> None:
    """Create all SQLModel tables.

    Called from the application lifespan on startup.  Alembic is the
    authoritative migration tool; this function is a safety-net for the
    very first boot (e.g. a fresh dev container) when no migrations have
    run yet.  It is a no-op if the tables already exist.
    """
    async with engine.begin() as conn:
        # Import models so SQLModel's metadata is populated
        import src.db.models as _  # noqa: F401
        await conn.run_sync(SQLModel.metadata.create_all)

