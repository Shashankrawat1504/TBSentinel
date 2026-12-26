"""MinIO object-storage client and bucket helpers.

All heavy I/O (upload, download, presign) is synchronous (MinIO SDK) and
must be run via ``asyncio.to_thread(...)`` from async FastAPI handlers.

Bucket strategy
---------------
cxr-images/     — original CXR uploads, keyed as ``{user_id}/{assessment_id}.jpg``
gradcam-outputs/ — Grad-CAM overlay PNGs,  keyed as ``{user_id}/{assessment_id}.png``

Both buckets are created on application startup (``ensure_buckets``).

Presigned URLs
--------------
Callers receive time-limited presigned URLs (default 1 hour) so the React
frontend can fetch images directly from MinIO without routing every byte
through the API server.  MinIO serves on 127.0.0.1:9000 locally; in
production replace ``minio_endpoint`` with a public hostname/CDN.
"""

from __future__ import annotations

import io
from datetime import timedelta
from functools import lru_cache

from minio import Minio
from minio.error import S3Error

from src.config import get_settings


@lru_cache
def get_minio_client() -> Minio:
    """Return the cached MinIO client singleton."""
    settings = get_settings()
    return Minio(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_secure,
    )


@lru_cache
def get_presigned_client() -> Minio:
    """Return the cached MinIO client configured for generating presigned browser URLs."""
    settings = get_settings()
    endpoint = settings.minio_public_endpoint or settings.minio_endpoint
    return Minio(
        endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_secure,
    )


def ensure_buckets() -> None:
    """Create the application buckets if they do not already exist.

    Called once at server startup.  Safe to call multiple times.
    """
    settings = get_settings()
    client = get_minio_client()
    for bucket in (settings.minio_bucket_images, settings.minio_bucket_gradcam):
        try:
            if not client.bucket_exists(bucket):
                client.make_bucket(bucket)
        except S3Error as exc:
            # Log but don't crash — missing buckets will surface as 500s on
            # the first upload attempt, which is more informative than a
            # startup failure when MinIO hasn't finished initializing.
            import logging
            logging.getLogger("storage").warning(
                "Could not create bucket %r: %s", bucket, exc
            )


def upload_bytes(
    bucket: str,
    key: str,
    data: bytes,
    content_type: str = "application/octet-stream",
) -> None:
    """Upload ``data`` to ``bucket/key`` synchronously.

    Call from async code via ``await asyncio.to_thread(upload_bytes, ...)``.
    """
    client = get_minio_client()
    client.put_object(
        bucket,
        key,
        data=io.BytesIO(data),
        length=len(data),
        content_type=content_type,
    )


def get_presigned_url(bucket: str, key: str, expires_seconds: int | None = None) -> str:
    """Return a presigned GET URL for ``bucket/key``.

    Call from async code via ``await asyncio.to_thread(get_presigned_url, ...)``.
    """
    settings = get_settings()
    client = get_presigned_client()
    expires = timedelta(seconds=expires_seconds or settings.minio_presign_expires)
    return client.presigned_get_object(bucket, key, expires=expires)


def object_exists(bucket: str, key: str) -> bool:
    """Return ``True`` if ``bucket/key`` exists."""
    client = get_minio_client()
    try:
        client.stat_object(bucket, key)
        return True
    except S3Error:
        return False



def check_minio_health() -> bool:
    """Return True if MinIO server is reachable."""
    try:
        client = get_minio_client()
        client.list_buckets()
        return True
    except Exception:
        return False
