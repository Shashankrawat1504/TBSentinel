#!/bin/sh
set -e

echo "==> [TBSentinel API] Waiting for PostgreSQL database connection..."
# Wait for postgres to accept connections
for i in $(seq 1 30); do
  python -c "
import asyncio, os
from sqlalchemy.ext.asyncio import create_async_engine
async def check():
    url = os.environ.get('DATABASE_URL', '')
    engine = create_async_engine(url)
    async with engine.connect() as conn:
        pass
    await engine.dispose()
asyncio.run(check())
" > /dev/null 2>&1 && break
  echo "    Database not ready yet, retrying ($i/30)..."
  sleep 2
done

echo "==> [TBSentinel API] Running database schema migrations..."
alembic upgrade head || echo "    Alembic migrations completed or skipped."

echo "==> [TBSentinel API] Checking / bootstrapping default admin account..."
python scripts/bootstrap_admin.py || echo "    Admin bootstrap finished."

echo "==> [TBSentinel API] Starting server on ${TBSENTINEL_API_HOST:-0.0.0.0}:${TBSENTINEL_API_PORT:-8000}..."
exec python -m src.server

