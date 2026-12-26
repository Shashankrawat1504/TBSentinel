"""Database models — SQLModel table definitions.

Design decisions:
- UUID primary keys: avoids sequential-ID enumeration attacks, safe for
  multi-node inserts in a future sharded setup.
- ``created_at`` / ``updated_at`` managed in Python (not DB triggers) for
  portability across PostgreSQL versions and easier unit testing.
- ``probabilities`` stored as JSON: the set of class names can change across
  model versions; a flexible JSON column handles that without migrations.
- All text lengths are capped to prevent pathological inputs.
- ``Assessment.patient_id`` is a de-identified string — never store a real
  government ID or name directly; callers are responsible for de-identification.
"""

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

import sqlalchemy as sa
from sqlmodel import Field, Relationship, SQLModel


def _utcnow() -> datetime:
    """Timezone-aware UTC timestamp (avoids the deprecated ``datetime.utcnow``)."""
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class UserRole(str, Enum):
    admin = "admin"
    clinician = "clinician"
    researcher = "researcher"


class AssessmentStatus(str, Enum):
    pending = "pending"       # prediction requested, not yet complete
    complete = "complete"     # prediction + optional Grad-CAM stored
    error = "error"           # inference or storage failure


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------


class Assessment(SQLModel, table=True):
    """One chest X-ray assessment — image, prediction, Grad-CAM, notes.

    An assessment is created when a clinician uploads a CXR image.
    The image is stored in MinIO; only its object key is kept here.
    """

    __tablename__ = "assessments"

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        primary_key=True,
        nullable=False,
    )

    # ------------------------------------------------------------------
    # Patient reference (de-identified — see module docstring)
    # ------------------------------------------------------------------
    patient_id: str = Field(index=True, max_length=128, nullable=False)

    # ------------------------------------------------------------------
    # Ownership
    # ------------------------------------------------------------------
    created_by: uuid.UUID = Field(
        foreign_key="users.id",
        index=True,
        nullable=False,
    )
    created_by_user: Optional["User"] = Relationship(back_populates="assessments")

    # ------------------------------------------------------------------
    # Object storage references (MinIO)
    # ------------------------------------------------------------------
    image_key: str = Field(nullable=False)           # cxr-images/<key>
    gradcam_key: Optional[str] = Field(default=None) # gradcam-outputs/<key>

    # ------------------------------------------------------------------
    # ML outputs
    # ------------------------------------------------------------------
    status: AssessmentStatus = Field(
        default=AssessmentStatus.pending, nullable=False, index=True
    )
    prediction: Optional[str] = Field(default=None, max_length=64)
    confidence: Optional[float] = Field(default=None)
    # JSON: {"Normal": 0.02, "TB": 0.91, "Pneumonia": 0.07}
    probabilities: Optional[dict[str, Any]] = Field(
        default=None,
        sa_column=sa.Column(sa.JSON, nullable=True),
    )
    model_version: str = Field(
        default="multiclass_efficientnet_b3", max_length=128, nullable=False
    )

    # ------------------------------------------------------------------
    # Clinical notes (free text, written by the reviewing clinician)
    # ------------------------------------------------------------------
    notes: Optional[str] = Field(default=None, max_length=8192)

    # ------------------------------------------------------------------
    # Timestamps
    # ------------------------------------------------------------------
    created_at: datetime = Field(
        default_factory=_utcnow,
        nullable=False,
        sa_column_kwargs={"index": True},
    )
    updated_at: datetime = Field(
        default_factory=_utcnow,
        sa_column=sa.Column(sa.DateTime(timezone=True), nullable=False, onupdate=_utcnow),
    )


# ---------------------------------------------------------------------------
# User
# ---------------------------------------------------------------------------


class User(SQLModel, table=True):
    """Application user — clinician, researcher, or admin."""

    __tablename__ = "users"

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        primary_key=True,
        nullable=False,
    )
    username: str = Field(unique=True, index=True, max_length=64, nullable=False)
    email: str = Field(unique=True, index=True, max_length=255, nullable=False)
    hashed_password: str = Field(nullable=False)
    role: UserRole = Field(default=UserRole.clinician, nullable=False)
    full_name: Optional[str] = Field(default=None, max_length=255)
    is_active: bool = Field(default=True, nullable=False)
    must_change_password: bool = Field(default=False, nullable=False)
    created_at: datetime = Field(
        default_factory=_utcnow,
        nullable=False,
        sa_column_kwargs={"index": True},
    )
    updated_at: datetime = Field(
        default_factory=_utcnow,
        sa_column=sa.Column(sa.DateTime(timezone=True), nullable=False, onupdate=_utcnow),
    )

    # Relationships
    assessments: list[Assessment] = Relationship(back_populates="created_by_user")

