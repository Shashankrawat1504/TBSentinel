"""Unit tests for user management schemas and logic."""

import pytest
from pydantic import ValidationError
from src.routers.users import CreateUserRequest, UpdateUserRequest, ResetPasswordRequest
from src.db.models import UserRole


def test_create_user_request_password_validation():
    # Valid password >= 10 chars
    req = CreateUserRequest(
        username="dr_smith",
        email="smith@hospital.org",
        password="securePassword123!",
        role=UserRole.clinician,
    )
    assert req.username == "dr_smith"
    assert req.role == UserRole.clinician

    # Short password < 10 chars should raise ValidationError
    with pytest.raises(ValidationError):
        CreateUserRequest(
            username="dr_smith",
            email="smith@hospital.org",
            password="short",
            role=UserRole.clinician,
        )


def test_reset_password_request_validation():
    # Valid password
    req = ResetPasswordRequest(new_password="aVeryLongSecurePassword")
    assert req.new_password == "aVeryLongSecurePassword"

    # Too short
    with pytest.raises(ValidationError):
        ResetPasswordRequest(new_password="short")


def test_update_user_request_defaults():
    req = UpdateUserRequest()
    assert req.role is None
    assert req.is_active is None
    assert req.full_name is None

    req2 = UpdateUserRequest(role=UserRole.admin, is_active=False, full_name="Dr. House")
    assert req2.role == UserRole.admin
    assert req2.is_active is False
    assert req2.full_name == "Dr. House"

