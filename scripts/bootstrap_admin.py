#!/usr/bin/env python
"""Non-interactive admin user bootstrap script for container environments.

Reads credentials from environment variables:
  - TBSENTINEL_ADMIN_USERNAME (default: "admin")
  - TBSENTINEL_ADMIN_EMAIL    (default: "admin@tbsentinel.local")
  - TBSENTINEL_ADMIN_PASSWORD (default: "tbsentinel2026")

If the admin user already exists, it exits cleanly without error (idempotent).
Safe to run on every container startup.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bootstrap_admin")


async def main() -> None:
    from src.config import get_settings

    settings = get_settings()

    from sqlmodel.ext.asyncio.session import AsyncSession
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlmodel import select

    from src.auth.security import hash_password, verify_password
    from src.db.models import User, UserRole
    from src.db.session import create_db_tables

    username = os.environ.get("TBSENTINEL_ADMIN_USERNAME", "admin").strip()
    email = os.environ.get("TBSENTINEL_ADMIN_EMAIL", "admin@tbsentinel.local").strip()
    password = os.environ.get("TBSENTINEL_ADMIN_PASSWORD", "tbsentinel2026").strip()

    is_default_password = (password == "tbsentinel2026")
    if is_default_password:
        logger.warning(
            "SECURITY WARNING: Bootstrapping admin with known default credentials! "
            "Forced password change will be required upon first sign-in."
        )

    engine = create_async_engine(settings.database_url, echo=False)
    Session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    try:
        # Ensure database tables exist
        await create_db_tables()

        async with Session() as session:
            result = await session.execute(select(User).where(User.username == username))
            user = result.scalars().first()
            if user:
                # If existing user is still using the known default password hash, ensure must_change_password is True
                if verify_password("tbsentinel2026", user.hashed_password):
                    if not getattr(user, "must_change_password", False):
                        user.must_change_password = True
                        session.add(user)
                        await session.commit()
                        logger.warning(
                            "Existing admin '%s' has default credentials. Flagged for mandatory password change.",
                            username,
                        )
                else:
                    logger.info("Admin user '%s' already exists with custom password. Skipping bootstrap.", username)
                return

            new_admin = User(
                username=username,
                email=email,
                hashed_password=hash_password(password),
                role=UserRole.admin,
                full_name="System Administrator",
                must_change_password=is_default_password,
            )
            session.add(new_admin)
            await session.commit()
            logger.info("Successfully bootstrapped admin user '%s' (%s).", username, email)
    except Exception as exc:
        logger.warning("Could not bootstrap admin user: %s", exc)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())

