"""Tests for credential security hardening and password change requirements."""

import pytest
from pydantic import ValidationError
from src.auth.router import ChangePasswordRequest
from src.auth.security import hash_password, verify_password
from src.db.models import User, Assessment, UserRole


def test_change_password_request_validation():
    # Valid change password request
    req = ChangePasswordRequest(
        current_password="tbsentinel2026",
        new_password="NewSecureClinicalPassword123!",
    )
    assert req.current_password == "tbsentinel2026"
    assert req.new_password == "NewSecureClinicalPassword123!"

    # Reject too short new password
    with pytest.raises(ValidationError) as exc:
        ChangePasswordRequest(
            current_password="tbsentinel2026",
            new_password="short",
        )
    assert "at least 10 characters" in str(exc.value)

    # Reject reusing the default development password
    with pytest.raises(ValidationError) as exc:
        ChangePasswordRequest(
            current_password="tbsentinel2026",
            new_password="tbsentinel2026",
        )
    assert "Cannot reuse the default development password" in str(exc.value)


def test_user_must_change_password_default():
    user = User(
        username="clinician_one",
        email="clinician@hospital.org",
        hashed_password=hash_password("password12345"),
        role=UserRole.clinician,
    )
    # Default is False
    assert user.must_change_password is False

    # Can be flagged True for default credential bootstrap
    flagged_user = User(
        username="admin",
        email="admin@hospital.org",
        hashed_password=hash_password("tbsentinel2026"),
        role=UserRole.admin,
        must_change_password=True,
    )
    assert flagged_user.must_change_password is True
