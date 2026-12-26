"""Users router — admin-level user management.

Endpoints
---------
GET  /api/v1/users/         — list all users (admin only)
POST /api/v1/users/         — create a new user (admin only)
GET  /api/v1/users/{id}     — get a specific user (admin or self)
PATCH /api/v1/users/{id}    — update role / active status (admin only)
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, field_validator
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.auth.dependencies import get_current_user, require_admin
from src.auth.security import hash_password
from src.db.models import User, UserRole
from src.db.session import get_session

router = APIRouter()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class UserResponse(BaseModel):
    id: str
    username: str
    email: str
    role: str
    full_name: Optional[str]
    is_active: bool
    created_at: datetime


class CreateUserRequest(BaseModel):
    username: str
    email: EmailStr
    password: str
    role: UserRole = UserRole.clinician
    full_name: Optional[str] = None

    @field_validator("password")
    @classmethod
    def password_strength(cls, v: str) -> str:
        if len(v) < 10:
            raise ValueError("Password must be at least 10 characters")
        return v


class UpdateUserRequest(BaseModel):
    role: Optional[UserRole] = None
    is_active: Optional[bool] = None
    full_name: Optional[str] = None


class ResetPasswordRequest(BaseModel):
    new_password: str

    @field_validator("new_password")
    @classmethod
    def password_strength(cls, v: str) -> str:
        if len(v) < 10:
            raise ValueError("Password must be at least 10 characters")
        return v


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_response(user: User) -> UserResponse:
    return UserResponse(
        id=str(user.id),
        username=user.username,
        email=user.email,
        role=user.role,
        full_name=user.full_name,
        is_active=user.is_active,
        created_at=user.created_at,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/", response_model=list[UserResponse], summary="List all users (admin)")
async def list_users(
    session: AsyncSession = Depends(get_session),
    _: User = Depends(require_admin),
) -> list[UserResponse]:
    result = await session.exec(select(User).order_by(User.created_at.desc()))
    return [_to_response(u) for u in result.all()]


@router.post(
    "/",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a user (admin)",
)
async def create_user(
    body: CreateUserRequest,
    session: AsyncSession = Depends(get_session),
    _: User = Depends(require_admin),
) -> UserResponse:
    # Uniqueness checks
    dup_username = await session.exec(
        select(User).where(User.username == body.username)
    )
    if dup_username.first():
        raise HTTPException(status_code=409, detail="Username already taken")

    dup_email = await session.exec(select(User).where(User.email == body.email))
    if dup_email.first():
        raise HTTPException(status_code=409, detail="Email already registered")

    user = User(
        username=body.username,
        email=body.email,
        hashed_password=hash_password(body.password),
        role=body.role,
        full_name=body.full_name,
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return _to_response(user)


@router.get("/{user_id}", response_model=UserResponse, summary="Get user by ID")
async def get_user(
    user_id: uuid.UUID,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    # Users can view their own profile; admins can view any
    if current_user.id != user_id and current_user.role != UserRole.admin:
        raise HTTPException(status_code=403, detail="Access denied")

    result = await session.exec(select(User).where(User.id == user_id))
    user: User | None = result.first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return _to_response(user)


@router.patch(
    "/{user_id}",
    response_model=UserResponse,
    summary="Update user role / status (admin)",
)
async def update_user(
    user_id: uuid.UUID,
    body: UpdateUserRequest,
    session: AsyncSession = Depends(get_session),
    admin: User = Depends(require_admin),
) -> UserResponse:
    result = await session.exec(select(User).where(User.id == user_id))
    user: User | None = result.first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if admin.id == user.id:
        if body.is_active is False:
            raise HTTPException(
                status_code=400,
                detail="You cannot deactivate your own administrator account",
            )
        if body.role is not None and body.role != UserRole.admin:
            raise HTTPException(
                status_code=400,
                detail="You cannot revoke your own administrator role",
            )

    if body.role is not None:
        user.role = body.role
    if body.is_active is not None:
        user.is_active = body.is_active
    if body.full_name is not None:
        user.full_name = body.full_name

    session.add(user)
    await session.commit()
    await session.refresh(user)
    return _to_response(user)


@router.post(
    "/{user_id}/reset-password",
    response_model=UserResponse,
    summary="Reset user password (admin)",
)
async def reset_password(
    user_id: uuid.UUID,
    body: ResetPasswordRequest,
    session: AsyncSession = Depends(get_session),
    _: User = Depends(require_admin),
) -> UserResponse:
    result = await session.exec(select(User).where(User.id == user_id))
    user: User | None = result.first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    user.hashed_password = hash_password(body.new_password)
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return _to_response(user)

