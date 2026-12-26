"""
TBSentinel API v2 — Extended server entry point.

This module extends the existing inference FastAPI application with:
  - PostgreSQL persistence  (SQLModel + asyncpg + Alembic)
  - JWT authentication      (python-jose + passlib/bcrypt)
  - Assessment CRUD         (MinIO object storage)
  - User management         (admin-gated)
  - CORS for the React frontend

The original inference endpoints (/health, /predict, /explain) are
preserved unchanged so the existing Streamlit frontend keeps working.

Architecture note
-----------------
We import the ``app`` object from ``src.inference.api`` rather than
creating a new one.  The inference module registers its routes via
decorators at import time, and the lifespan context loads the model.
We then attach additional routers under the /api/v1 prefix.

This approach avoids running two separate servers (legacy + v2) and means
the Swagger UI at /docs shows the full API surface in one place.

Run
---
    python -m src.server          # production (reload=False)
    uvicorn src.server:app --reload   # development hot-reload
"""

from __future__ import annotations

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import get_settings

logger = logging.getLogger("tbsentinel.server")
settings = get_settings()

# ---------------------------------------------------------------------------
# Import the existing inference app (all original routes + lifespan preserved)
# ---------------------------------------------------------------------------
from src.inference.api import app  # noqa: E402  (must come after settings)

# ---------------------------------------------------------------------------
# CORS — allow the Vite dev server and production React origin
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Database + MinIO startup (injected alongside the inference lifespan)
# ---------------------------------------------------------------------------
# FastAPI supports multiple startup event handlers even when lifespan= is set
# on the app, as long as they are registered BEFORE the first request.
# We use on_event (still functional in FastAPI ≥ 0.100) here because we cannot
# replace the inference module's lifespan without modifying it.


@app.on_event("startup")  # type: ignore[attr-defined]
async def _init_db_and_storage() -> None:
    """Ensure DB tables and MinIO buckets exist on first boot."""
    import asyncio

    from src.db.session import create_db_tables
    from src.storage import ensure_buckets

    logger.info("Initialising database tables…")
    await create_db_tables()
    logger.info("Initialising MinIO buckets…")
    await asyncio.to_thread(ensure_buckets)
    logger.info("Backend services ready.")


# ---------------------------------------------------------------------------
# API v1 routers
# ---------------------------------------------------------------------------
from src.auth.router import router as auth_router  # noqa: E402
from src.routers.assessments import router as assessments_router  # noqa: E402
from src.routers.users import router as users_router  # noqa: E402
from src.routers.federation import router as federation_router  # noqa: E402

app.include_router(auth_router, prefix="/api/v1/auth", tags=["Auth"])
app.include_router(assessments_router, prefix="/api/v1/assessments", tags=["Assessments"])
app.include_router(users_router, prefix="/api/v1/users", tags=["Users"])
app.include_router(federation_router, prefix="/api/v1/federation", tags=["Federated Learning"])

# ---------------------------------------------------------------------------
# Update the OpenAPI metadata now that we've extended the app
# ---------------------------------------------------------------------------
app.title = "TBSentinel API"
app.version = settings.app_version
app.description = (
    "Clinical Decision Support System for chest X-ray triage — "
    "Normal / Tuberculosis / Pneumonia with Grad-CAM, federated learning, "
    "patient assessment history, and JWT-secured multi-user access."
)

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "src.server:app",
        host=settings.cors_origins_list and "0.0.0.0" or "127.0.0.1",
        port=8000,
        reload=settings.is_development,
        log_level="info",
    )

