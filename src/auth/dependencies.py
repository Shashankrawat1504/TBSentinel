"""FastAPI dependencies for authentication.

``get_current_user`` is the primary dependency — inject it wherever you need
an authenticated user::

    @router.get("/my-resource")
    async def my_endpoint(user: User = Depends(get_current_user)):
        ...

``require_admin`` layers a role check on top::

    @router.delete("/users/{id}")
    async def delete_user(user: User = Depends(require_admin)):
        ...
"""

from __future__ import annotations

import uuid

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.auth.security import decode_token
from src.db.models import User, UserRole
from src.db.session import get_session

# tokenUrl must match the login endpoint path exactly so Swagger UI's
# "Authorize" button works out of the box.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")

_CREDENTIALS_EXCEPTION = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Could not validate credentials",
    headers={"WWW-Authenticate": "Bearer"},
)


async def get_current_user(
    token: str = Depends(oauth2_scheme),
    session: AsyncSession = Depends(get_session),
) -> User:
    """Resolve a Bearer token to a ``User`` row.

    Raises 401 if the token is invalid, expired, or the user no longer exists.
    Raises 403 if the account has been deactivated.
    """
    try:
        payload = decode_token(token)
        if payload.get("type") != "access":
            raise _CREDENTIALS_EXCEPTION
        user_id_str: str | None = payload.get("sub")
        if not user_id_str:
            raise _CREDENTIALS_EXCEPTION
        user_id = uuid.UUID(user_id_str)
    except (JWTError, ValueError):
        raise _CREDENTIALS_EXCEPTION

    result = await session.exec(select(User).where(User.id == user_id))
    user: User | None = result.first()

    if user is None:
        raise _CREDENTIALS_EXCEPTION
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is disabled",
        )
    return user


async def require_admin(
    current_user: User = Depends(get_current_user),
) -> User:
    """Like ``get_current_user`` but additionally requires the ``admin`` role."""
    if current_user.role != UserRole.admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return current_user


async def require_researcher_or_admin(
    current_user: User = Depends(get_current_user),
) -> User:
    """Requires role 'admin' or 'researcher'."""
    if current_user.role not in (UserRole.admin, UserRole.researcher):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Researcher or Administrator access required",
        )
    return current_user

