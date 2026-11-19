"""Pydantic schemas for user-related requests and responses."""

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, EmailStr, Field


class UserCreate(BaseModel):
    """Schema for user registration."""

    email: EmailStr
    username: str = Field(..., min_length=3, max_length=100)
    password: str = Field(..., min_length=6, max_length=128)


class UserLogin(BaseModel):
    """Schema for user login."""

    email: EmailStr
    password: str


class UserResponse(BaseModel):
    """Schema for returning user data (no password)."""

    id: int
    email: str
    username: str
    city: str | None = None
    city_latitude: float | None = None
    city_longitude: float | None = None
    is_admin: bool = False
    notify_enabled: bool = False
    notify_period: str = "evening"
    created_at: datetime

    model_config = {"from_attributes": True}


class UserProfileUpdate(BaseModel):
    """Schema for updating user profile."""

    city: str | None = None
    city_latitude: float | None = Field(None, ge=-90, le=90)
    city_longitude: float | None = Field(None, ge=-180, le=180)


class NotificationSettings(BaseModel):
    """Ustawienia codziennego e-maila z prognozą."""

    enabled: bool
    period: Literal["morning", "evening"] = "evening"


class PasswordChange(BaseModel):
    """Schema for changing the password of the logged-in user."""

    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=6, max_length=128)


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
