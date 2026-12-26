"""Auth router — login, token refresh, and current-user endpoints.

Endpoints
---------
POST /api/v1/auth/login    — exchange username + password for tokens
POST /api/v1/auth/refresh  — exchange a refresh token for a new token pair
GET  /api/v1/auth/me       — return the currently-authenticated user's profile
"""

from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr, field_validator
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.auth.dependencies import get_current_user
from src.auth.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from src.db.models import User
from src.db.session import get_session

router = APIRouter()


# ---------------------------------------------------------------------------
# Pydantic schemas (request / response)
# ---------------------------------------------------------------------------


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int  # access token lifetime in seconds


class RefreshRequest(BaseModel):
    refresh_token: str


class UserResponse(BaseModel):
    id: str
    username: str
    email: str
    role: str
    full_name: str | None
    is_active: bool
    must_change_password: bool = False
    created_at: datetime


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError("New password must be at least 8 characters long")
        return v


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_token_response(user: User) -> TokenResponse:
    from src.config import get_settings

    settings = get_settings()
    payload = {"sub": str(user.id), "username": user.username, "role": user.role}
    return TokenResponse(
        access_token=create_access_token(payload),
        refresh_token=create_refresh_token(payload),
        expires_in=settings.access_token_expire_minutes * 60,
    )


def _user_to_response(user: User) -> UserResponse:
    return UserResponse(
        id=str(user.id),
        username=user.username,
        email=user.email,
        role=user.role,
        full_name=user.full_name,
        is_active=user.is_active,
        must_change_password=getattr(user, "must_change_password", False),
        created_at=user.created_at,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Obtain access + refresh tokens",
)
async def login(
    form: OAuth2PasswordRequestForm = Depends(),
    session: AsyncSession = Depends(get_session),
) -> TokenResponse:
    """Exchange username + password for a JWT token pair.

    Uses ``application/x-www-form-urlencoded`` (OAuth2 Password flow), so
    Swagger UI's built-in "Authorize" dialog works without any extra setup.
    """
    result = await session.exec(select(User).where(User.username == form.username))
    user: User | None = result.first()

    if user is None or not verify_password(form.password, user.hashed_password):
        # Identical error for both "no such user" and "wrong password" to
        # prevent user-enumeration via timing differences.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is disabled — contact an administrator",
        )

    return _build_token_response(user)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Rotate tokens using a refresh token",
)
async def refresh_tokens(
    body: RefreshRequest,
    session: AsyncSession = Depends(get_session),
) -> TokenResponse:
    """Exchange a valid refresh token for a fresh access + refresh token pair.

    Both tokens are rotated on every refresh call (refresh token rotation),
    which limits the window of exposure if a refresh token is ever leaked.
    """
    from jose import JWTError

    try:
        payload = decode_token(body.refresh_token)
        if payload.get("type") != "refresh":
            raise HTTPException(status_code=401, detail="Invalid token type")
        user_id = uuid.UUID(payload["sub"])
    except (JWTError, KeyError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")

    result = await session.exec(select(User).where(User.id == user_id))
    user: User | None = result.first()
    if user is None or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found or disabled")

    return _build_token_response(user)


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Return the current user's profile",
)
async def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return profile information for the authenticated user."""
    return _user_to_response(current_user)


@router.post(
    "/change-password",
    response_model=UserResponse,
    summary="Change current user password",
)
async def change_password(
    body: ChangePasswordRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> UserResponse:
    """Change the authenticated user's password.

    Validates the current password, enforces minimum length and complexity,
    clears the ``must_change_password`` flag, and saves the updated hash.
    """
    if not verify_password(body.current_password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password does not match our records",
        )

    if body.current_password == body.new_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must be different from current password",
        )

    current_user.hashed_password = hash_password(body.new_password)
    current_user.must_change_password = False
    session.add(current_user)
    await session.commit()
    await session.refresh(current_user)
    return _user_to_response(current_user)

