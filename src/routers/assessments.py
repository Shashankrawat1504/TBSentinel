"""Assessments router — create, list, retrieve, and annotate CXR assessments.

Flow for a new assessment
--------------------------
1. ``POST /api/v1/assessments/`` — multipart form with image + patient_id.
   a. Image bytes are uploaded to MinIO ``cxr-images/<user_id>/<id>.jpg``.
   b. The API calls the local inference service (internal function call, not HTTP).
   c. The Assessment record is written to PostgreSQL with status=complete.
   d. The full assessment is returned.
2. ``GET /api/v1/assessments/{id}/image-url`` — returns a presigned MinIO URL
   so the React frontend fetches the image directly (avoids routing image bytes
   through the API).
3. ``GET /api/v1/assessments/{id}/gradcam-url`` — same for the Grad-CAM overlay
   (populated if ``/explain`` was invoked for this assessment).

Pagination
----------
All list endpoints use cursor-based pagination via ``before_id`` (UUID of
the last seen item) and ``limit`` (max items, capped at 100).  This is more
stable than offset-based pagination on frequently-inserted tables.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.auth.dependencies import get_current_user
from src.config import get_settings
from src.db.models import Assessment, AssessmentStatus, User
from src.db.session import get_session
from src.storage import (
    check_minio_health,
    get_minio_client,
    get_presigned_url,
    upload_bytes,
)

router = APIRouter()
settings = get_settings()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class AssessmentSummary(BaseModel):
    """Lightweight row returned in list responses."""

    id: str
    patient_id: str
    prediction: Optional[str]
    confidence: Optional[float]
    status: str
    model_version: str
    created_at: datetime
    notes: Optional[str] = None
    created_by: Optional[str] = None


class AssessmentDetail(AssessmentSummary):
    """Full assessment record returned on create / retrieve."""

    probabilities: Optional[dict[str, float]]
    image_key: str
    gradcam_key: Optional[str]
    created_by: str
    image_url: Optional[str] = None
    gradcam_url: Optional[str] = None
    overlay_base64: Optional[str] = None


class NotesUpdate(BaseModel):
    notes: str


class AssessmentStatsResponse(BaseModel):
    total_assessments: int
    normal_count: int
    tb_count: int
    pneumonia_count: int
    other_count: int
    avg_confidence: float
    assessments_today: int
    assessments_this_week: int
    status_breakdown: dict[str, int]
    minio_online: bool


class AssessmentListResponse(BaseModel):
    items: list[AssessmentSummary]
    total: int
    limit: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_summary(a: Assessment) -> AssessmentSummary:
    return AssessmentSummary(
        id=str(a.id),
        patient_id=a.patient_id,
        prediction=a.prediction,
        confidence=a.confidence,
        status=a.status,
        model_version=a.model_version,
        created_at=a.created_at,
        notes=a.notes,
        created_by=str(a.created_by),
    )


def _to_detail(a: Assessment, overlay_base64: str | None = None) -> AssessmentDetail:
    image_url = None
    gradcam_url = None
    try:
        if a.image_key:
            image_url = get_presigned_url(settings.minio_bucket_images, a.image_key)
    except Exception:
        pass

    try:
        if a.gradcam_key:
            gradcam_url = get_presigned_url(settings.minio_bucket_gradcam, a.gradcam_key)
    except Exception:
        pass

    return AssessmentDetail(
        id=str(a.id),
        patient_id=a.patient_id,
        prediction=a.prediction,
        confidence=a.confidence,
        status=a.status,
        model_version=a.model_version,
        probabilities=a.probabilities,
        notes=a.notes,
        image_key=a.image_key,
        gradcam_key=a.gradcam_key,
        created_by=str(a.created_by),
        created_at=a.created_at,
        image_url=image_url,
        gradcam_url=gradcam_url,
        overlay_base64=overlay_base64,
    )


async def _run_inference(image_bytes: bytes) -> dict[str, Any]:
    """Call the in-process inference service with evaluation transform."""
    from src.inference.api import inference_service

    if inference_service is None:
        raise HTTPException(
            status_code=503,
            detail="Inference service not loaded — check model checkpoint",
        )

    import io
    import numpy as np
    from PIL import Image as PILImage

    # Decode image to RGB
    image = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
    img_array = np.array(image)

    # Apply preprocessing transform
    transformed = inference_service.eval_transform(image=img_array)
    image_tensor = transformed["image"].unsqueeze(0)

    # Run explain in thread (computes both prediction and Grad-CAM overlay)
    explanation = await asyncio.to_thread(inference_service.explain, image_tensor)
    return explanation


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/",
    response_model=AssessmentDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new CXR assessment",
)
async def create_assessment(
    patient_id: str = Form(..., max_length=128, description="De-identified patient ID"),
    notes: Optional[str] = Form(None, max_length=8192),
    image: UploadFile = File(..., description="Chest X-ray image (JPEG / PNG)"),
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> AssessmentDetail:
    """Upload a CXR image, run inference, generate Grad-CAM, and persist the assessment."""

    # Validate content type
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG/PNG)")

    image_bytes = await image.read()
    if len(image_bytes) > 20 * 1024 * 1024:  # 20 MB hard cap
        raise HTTPException(status_code=413, detail="Image must be smaller than 20 MB")

    # Create DB record (pending)
    assessment_id = uuid.uuid4()
    image_key = f"{current_user.id}/{assessment_id}.jpg"

    assessment = Assessment(
        id=assessment_id,
        patient_id=patient_id,
        created_by=current_user.id,
        image_key=image_key,
        status=AssessmentStatus.pending,
        notes=notes,
    )
    session.add(assessment)
    await session.flush()  # get the row in DB without committing

    overlay_base64: str | None = None
    gradcam_key: str | None = None

    try:
        # Upload image to MinIO
        try:
            await asyncio.to_thread(
                upload_bytes,
                settings.minio_bucket_images,
                image_key,
                image_bytes,
                image.content_type or "image/jpeg",
            )
        except Exception as storage_err:
            import logging
            logging.getLogger("assessments").warning("MinIO image upload warning: %s", storage_err)

        # Run inference + Grad-CAM
        result = await _run_inference(image_bytes)

        # Update assessment with results
        assessment.prediction = result.get("predicted_class_name")
        assessment.confidence = result.get("confidence")
        assessment.probabilities = result.get("probabilities")
        assessment.model_version = "multiclass_efficientnet_b3"

        # Generate Grad-CAM overlay PNG bytes & upload
        overlay_arr = result.get("overlay")
        if overlay_arr is not None:
            import base64
            import io
            import numpy as np
            from PIL import Image as PILImage

            buf = io.BytesIO()
            PILImage.fromarray(overlay_arr.astype(np.uint8)).save(buf, format="PNG")
            overlay_png_bytes = buf.getvalue()
            overlay_base64 = base64.b64encode(overlay_png_bytes).decode("ascii")

            gradcam_key = f"{current_user.id}/{assessment_id}.png"
            assessment.gradcam_key = gradcam_key
            try:
                await asyncio.to_thread(
                    upload_bytes,
                    settings.minio_bucket_gradcam,
                    gradcam_key,
                    overlay_png_bytes,
                    "image/png",
                )
            except Exception as storage_err:
                import logging
                logging.getLogger("assessments").warning("MinIO gradcam upload warning: %s", storage_err)

        assessment.status = AssessmentStatus.complete

    except HTTPException:
        assessment.status = AssessmentStatus.error
        raise
    except Exception as exc:
        assessment.status = AssessmentStatus.error
        raise HTTPException(
            status_code=500, detail=f"Inference failed: {exc}"
        ) from exc
    finally:
        # Commit whatever status we have
        await session.commit()
        await session.refresh(assessment)

    return _to_detail(assessment, overlay_base64=overlay_base64)


@router.get(
    "/",
    response_model=AssessmentListResponse,
    summary="List assessments (paginated, filterable)",
)
async def list_assessments(
    limit: int = 20,
    offset: int = 0,
    patient_id: Optional[str] = None,
    prediction: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
    min_confidence: Optional[float] = None,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> AssessmentListResponse:
    """Return a paginated list of the current user's assessments.

    Admins and researchers see all assessments; clinicians see only their own.
    """
    from src.db.models import UserRole

    limit = min(limit, 100)  # cap at 100 rows per page
    query = select(Assessment)

    # Role-based row visibility
    if current_user.role == UserRole.clinician:
        query = query.where(Assessment.created_by == current_user.id)

    if search:
        search_pattern = f"%{search.strip()}%"
        query = query.where(
            (Assessment.patient_id.ilike(search_pattern))
            | (Assessment.notes.ilike(search_pattern))
        )

    if patient_id:
        query = query.where(Assessment.patient_id.ilike(f"%{patient_id.strip()}%"))

    if prediction:
        query = query.where(Assessment.prediction.ilike(prediction.strip()))

    if status:
        query = query.where(Assessment.status == status.strip())

    if min_confidence is not None:
        query = query.where(Assessment.confidence >= min_confidence)

    # Total count (before pagination)
    count_result = await session.exec(query)
    total = len(count_result.all())

    # Paginated result
    query = query.order_by(Assessment.created_at.desc()).offset(offset).limit(limit)
    result = await session.exec(query)
    items = [_to_summary(a) for a in result.all()]

    return AssessmentListResponse(items=items, total=total, limit=limit)


@router.get(
    "/stats",
    response_model=AssessmentStatsResponse,
    summary="Get aggregated assessment statistics (RBAC-scoped)",
)
async def get_assessment_stats(
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> AssessmentStatsResponse:
    """Return aggregated screening telemetry for the dashboard."""
    from datetime import datetime, timedelta, timezone
    from src.db.models import UserRole

    now = datetime.now(timezone.utc)
    today_start = datetime(now.year, now.month, now.day, tzinfo=timezone.utc)
    week_start = now - timedelta(days=7)

    query = select(Assessment)
    if current_user.role == UserRole.clinician:
        query = query.where(Assessment.created_by == current_user.id)

    result = await session.exec(query)
    all_assessments = result.all()

    total = len(all_assessments)
    normal_cnt = 0
    tb_cnt = 0
    pneumonia_cnt = 0
    other_cnt = 0
    confidence_sum = 0.0
    confidence_count = 0
    today_cnt = 0
    week_cnt = 0
    status_dict = {"complete": 0, "pending": 0, "error": 0}

    for a in all_assessments:
        pred = (a.prediction or "").lower()
        if "normal" in pred:
            normal_cnt += 1
        elif "tb" in pred or "tuberculosis" in pred:
            tb_cnt += 1
        elif "pneumonia" in pred:
            pneumonia_cnt += 1
        elif a.prediction:
            other_cnt += 1

        if a.confidence is not None:
            confidence_sum += a.confidence
            confidence_count += 1

        c_at = a.created_at
        if c_at.tzinfo is None:
            c_at = c_at.replace(tzinfo=timezone.utc)

        if c_at >= today_start:
            today_cnt += 1
        if c_at >= week_start:
            week_cnt += 1

        st = (a.status or "complete").lower()
        status_dict[st] = status_dict.get(st, 0) + 1

    avg_conf = (confidence_sum / confidence_count) if confidence_count > 0 else 0.0
    minio_ok = await asyncio.to_thread(check_minio_health)

    return AssessmentStatsResponse(
        total_assessments=total,
        normal_count=normal_cnt,
        tb_count=tb_cnt,
        pneumonia_count=pneumonia_cnt,
        other_count=other_cnt,
        avg_confidence=round(avg_conf, 4),
        assessments_today=today_cnt,
        assessments_this_week=week_cnt,
        status_breakdown=status_dict,
        minio_online=minio_ok,
    )


@router.get(
    "/{assessment_id}",
    response_model=AssessmentDetail,
    summary="Get a specific assessment",
)
async def get_assessment(
    assessment_id: uuid.UUID,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> AssessmentDetail:
    from src.db.models import UserRole

    result = await session.exec(
        select(Assessment).where(Assessment.id == assessment_id)
    )
    assessment: Assessment | None = result.first()

    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")

    # Clinicians can only view their own assessments
    if (
        current_user.role == UserRole.clinician
        and assessment.created_by != current_user.id
    ):
        raise HTTPException(status_code=403, detail="Access denied")

    return _to_detail(assessment)


@router.patch(
    "/{assessment_id}/notes",
    response_model=AssessmentDetail,
    summary="Update clinical notes on an assessment",
)
async def update_notes(
    assessment_id: uuid.UUID,
    body: NotesUpdate,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> AssessmentDetail:
    result = await session.exec(
        select(Assessment).where(Assessment.id == assessment_id)
    )
    assessment: Assessment | None = result.first()

    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    if assessment.created_by != current_user.id:
        raise HTTPException(status_code=403, detail="Can only edit your own assessments")

    assessment.notes = body.notes
    session.add(assessment)
    await session.commit()
    await session.refresh(assessment)
    return _to_detail(assessment)


@router.get(
    "/{assessment_id}/image-url",
    summary="Get a presigned URL for the CXR image",
)
async def get_image_url(
    assessment_id: uuid.UUID,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> dict[str, str]:
    result = await session.exec(
        select(Assessment).where(Assessment.id == assessment_id)
    )
    assessment: Assessment | None = result.first()
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")

    url = await asyncio.to_thread(
        get_presigned_url, settings.minio_bucket_images, assessment.image_key
    )
    return {"url": url, "expires_in": str(settings.minio_presign_expires)}


@router.get(
    "/{assessment_id}/gradcam-url",
    summary="Get a presigned URL for the Grad-CAM overlay",
)
async def get_gradcam_url(
    assessment_id: uuid.UUID,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> dict[str, str]:
    result = await session.exec(
        select(Assessment).where(Assessment.id == assessment_id)
    )
    assessment: Assessment | None = result.first()
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    if not assessment.gradcam_key:
        raise HTTPException(status_code=404, detail="Grad-CAM not available for this assessment")

    url = await asyncio.to_thread(
        get_presigned_url, settings.minio_bucket_gradcam, assessment.gradcam_key
    )
    return {"url": url, "expires_in": str(settings.minio_presign_expires)}

