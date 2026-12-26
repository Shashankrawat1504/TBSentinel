#!/usr/bin/env python
"""Bootstrap script — creates the initial admin user.

Run once after applying the first Alembic migration::

    # 1. Start the database
    docker compose up postgres -d

    # 2. Apply migrations
    alembic upgrade head

    # 3. Create the admin user
    python scripts/create_admin.py

The script reads the database URL from .env / environment variables, so it
works in any environment without hardcoded credentials.
"""

from __future__ import annotations

import asyncio
import getpass
import sys


async def main() -> None:
    # Load settings (reads .env automatically)
    from src.config import get_settings

    settings = get_settings()

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlmodel import select

    from src.auth.security import hash_password
    from src.db.models import User, UserRole
    from src.db.session import create_db_tables

    engine = create_async_engine(settings.database_url, echo=False)
    Session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    # Ensure tables exist
    await create_db_tables()

    print("\n=== TBSentinel — Create Admin User ===\n")
    username = input("Admin username [admin]: ").strip() or "admin"
    email = input("Admin email: ").strip()
    if not email:
        print("Email is required.")
        sys.exit(1)

    password = getpass.getpass("Admin password (min 10 chars): ")
    if len(password) < 10:
        print("Password too short.")
        sys.exit(1)

    confirm = getpass.getpass("Confirm password: ")
    if password != confirm:
        print("Passwords do not match.")
        sys.exit(1)

    async with Session() as session:
        # Check for duplicate
        existing = await session.exec(select(User).where(User.username == username))
        if existing.first():
            print(f"\n[ERROR] User '{username}' already exists.")
            sys.exit(1)

        user = User(
            username=username,
            email=email,
            hashed_password=hash_password(password),
            role=UserRole.admin,
            full_name="Administrator",
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)

    print(f"\n[OK] Admin user '{username}' created successfully.")
    print(f"     ID: {user.id}")
    print("\nYou can now log in at POST /api/v1/auth/login\n")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())

