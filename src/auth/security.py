"""Password hashing and JWT token utilities.

Security choices:
- bcrypt (via ``passlib``) for password hashing: adaptive cost factor,
  resistant to GPU brute-force.
- ``python-jose`` with HS256 for JWTs: symmetric signature, fast verification,
  appropriate for single-server deployments. Switch to RS256 (asymmetric) if
  you need a public token-verification endpoint without sharing the secret.
- Access tokens expire in 60 minutes (configurable); refresh tokens in 7 days.
- Both token types carry a ``"type"`` claim so they cannot be substituted for
  each other even if an attacker intercepts one.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
from jose import jwt

from src.config import get_settings


def hash_password(plain: str) -> str:
    """Return a bcrypt hash of ``plain``."""
    pwd_bytes = plain.encode("utf-8")[:72]
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(pwd_bytes, salt).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """Return ``True`` if ``plain`` matches ``hashed``."""
    try:
        return bcrypt.checkpw(plain.encode("utf-8")[:72], hashed.encode("utf-8"))
    except Exception:
        return False


def _make_token(data: dict[str, Any], expires_delta: timedelta, token_type: str) -> str:
    settings = get_settings()
    expire = datetime.now(timezone.utc) + expires_delta
    payload = {**data, "exp": expire, "iat": datetime.now(timezone.utc), "type": token_type}
    return jwt.encode(payload, settings.secret_key, algorithm=settings.algorithm)


def create_access_token(data: dict[str, Any]) -> str:
    """Return a short-lived access JWT."""
    settings = get_settings()
    return _make_token(
        data,
        timedelta(minutes=settings.access_token_expire_minutes),
        "access",
    )


def create_refresh_token(data: dict[str, Any]) -> str:
    """Return a long-lived refresh JWT."""
    settings = get_settings()
    return _make_token(
        data,
        timedelta(days=settings.refresh_token_expire_days),
        "refresh",
    )


def decode_token(token: str) -> dict[str, Any]:
    """Decode and verify ``token``; raise ``JWTError`` on failure."""
    settings = get_settings()
    return jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])

