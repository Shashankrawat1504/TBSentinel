"""Alembic environment configuration for async SQLModel / PostgreSQL.

Key design choices
------------------
- ``run_migrations_online`` uses ``AsyncEngine`` so we never need a sync
  driver just for migrations.
- Models are imported here so SQLModel's ``metadata`` is populated before
  ``autogenerate`` introspects it.
- The database URL is read from the ``ALEMBIC_DATABASE_URL`` environment
  variable first, then falls back to the ``sqlalchemy.url`` key in
  ``alembic.ini``.  Set the env var in CI / production; leave alembic.ini
  pointing at the local dev database.
"""

from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel

# Import ALL models so SQLModel populates its metadata.
# Add new model modules here as you create them.
import src.db.models  # noqa: F401

# Alembic Config object — gives access to values in alembic.ini
config = context.config

# Interpret the config file for Python logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# SQLModel's shared metadata (populated by importing the model modules above)
target_metadata = SQLModel.metadata


def get_url() -> str:
    """Return the database URL, preferring the environment variable."""
    return (
        os.environ.get("ALEMBIC_DATABASE_URL")
        or os.environ.get("DATABASE_URL")
        or config.get_main_option("sqlalchemy.url", "")
    )


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emit SQL to stdout, no DB connection).

    Useful for generating a SQL script to review or apply manually.
    """
    context.configure(
        url=get_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Run migrations against a live database using the async engine."""
    connectable = create_async_engine(get_url(), echo=False)

    async with connectable.connect() as connection:
        await connection.run_sync(
            lambda conn: context.configure(
                connection=conn,
                target_metadata=target_metadata,
                compare_type=True,
                # Render AS IDENTITY instead of SERIAL for Postgres ≥ 10
                render_as_batch=False,
            )
        )
        async with connection.begin():
            await connection.run_sync(lambda _: context.run_migrations())

    await connectable.dispose()


def run_migrations_online() -> None:
    """Entry point for online (connected) migration mode."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

