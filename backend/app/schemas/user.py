"""Pydantic schemas for user-related requests and responses."""

import re
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
MAX_BCRYPT_BYTES = 72


def _check_bcrypt_bytes(value: str) -> str:
    if len(value.encode("utf-8")) > MAX_BCRYPT_BYTES:
        raise ValueError("Hasło może mieć maksymalnie 72 bajty (UTF-8).")
    return value


def _no_control_chars(value: str, label: str) -> str:
    if _CONTROL_CHARS.search(value):
        raise ValueError(f"{label} nie może zawierać znaków sterujących ani nowej linii.")
    return value


class UserCreate(BaseModel):
    """Schema for user registration."""

    email: EmailStr
    username: str = Field(..., min_length=3, max_length=60)
    password: str = Field(..., min_length=8, max_length=72)

    @field_validator("username")
    @classmethod
    def strip_username(cls, value: str) -> str:
        cleaned = value.strip()
        _no_control_chars(cleaned, "Nazwa użytkownika")
        if len(cleaned) < 3:
            raise ValueError("Nazwa użytkownika musi mieć co najmniej 3 znaki.")
        return cleaned

    @field_validator("password")
    @classmethod
    def validate_password_bytes(cls, value: str) -> str:
        return _check_bcrypt_bytes(value)


class UserLogin(BaseModel):
    """Schema for user login."""

    email: EmailStr
    password: str = Field(..., min_length=1, max_length=72)

    @field_validator("password")
    @classmethod
    def validate_password_bytes(cls, value: str) -> str:
        return _check_bcrypt_bytes(value)


class EmailVerifyRequest(BaseModel):
    """Schema for POST /api/auth/verify-email."""

    token: str = Field(..., min_length=10, max_length=2048)


class UserResponse(BaseModel):
    """Schema for returning user data (no password)."""

    id: int
    email: str
    username: str
    city: str | None = None
    city_latitude: float | None = None
    city_longitude: float | None = None
    is_admin: bool = False
    email_verified: bool = False
    notify_enabled: bool = False
    notify_period: str = "evening"
    created_at: datetime

    model_config = {"from_attributes": True}


class UserProfileUpdate(BaseModel):
    """Schema for updating user profile."""

    city: str | None = Field(None, max_length=120)
    city_latitude: float | None = Field(None, ge=-90, le=90)
    city_longitude: float | None = Field(None, ge=-180, le=180)

    @field_validator("city")
    @classmethod
    def clean_city(cls, value: str | None) -> str | None:
        if value is None:
            return None
        _no_control_chars(value, "Nazwa miejscowości")
        return value

    @model_validator(mode="after")
    def validate_coord_pair(self) -> "UserProfileUpdate":
        if (self.city_latitude is None) != (self.city_longitude is None):
            raise ValueError("Podaj jednocześnie szerokość i długość geograficzną (albo wyczyść obie).")
        return self


class NotificationSettings(BaseModel):
    """Ustawienia codziennego e-maila z prognozą."""

    enabled: bool
    period: Literal["morning", "evening"] = "evening"


class PasswordChange(BaseModel):
    """Schema for changing the password of the logged-in user."""

    current_password: str = Field(..., min_length=1, max_length=72)
    new_password: str = Field(..., min_length=8, max_length=72)

    @field_validator("current_password", "new_password")
    @classmethod
    def validate_password_bytes(cls, value: str) -> str:
        return _check_bcrypt_bytes(value)


class AccountDelete(BaseModel):
    """Schema for permanent self-service account deletion (requires current password)."""

    password: str = Field(..., min_length=1, max_length=72)

    @field_validator("password")
    @classmethod
    def validate_password_bytes(cls, value: str) -> str:
        return _check_bcrypt_bytes(value)


class CitySearchResult(BaseModel):
    """Schema for city search suggestions from geocoding."""

    id: int | None = None
    name: str
    latitude: float
    longitude: float
    country: str | None = None
    country_code: str | None = None
    admin1: str | None = None  # Województwo / region


class Token(BaseModel):
    """Schema for JWT token response."""

    access_token: str
    token_type: str = "bearer"
    user: UserResponse
