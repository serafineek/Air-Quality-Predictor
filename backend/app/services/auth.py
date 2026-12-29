"""Authentication service: bcrypt password hashing and PyJWT token management."""

from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import jwt
from jwt import InvalidTokenError

from app.config import settings

EMAIL_VERIFY_EXPIRE_HOURS = 24
BCRYPT_ROUNDS = 12
# Stały hash do ochrony przed timing oracle w /api/auth/login gdy konto nie istnieje.
DUMMY_PASSWORD_HASH = bcrypt.hashpw(b"airq-timing-guard-placeholder", bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode("utf-8")


def hash_password(password: str) -> str:
    """Hash a plain-text password using bcrypt."""
    raw = password.encode("utf-8")
    return bcrypt.hashpw(raw, bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain-text password against its bcrypt hash."""
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def create_access_token(
    user_id: int,
    token_version: int,
    email: str,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Create a signed JWT access token bound to user id, email and token_version."""
    now = datetime.now(timezone.utc)
    expire = now + (
        expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    payload = {
        "sub": str(user_id),
        "ver": int(token_version),
        "email": email.strip().lower(),
        "iat": int(now.timestamp()),
        "exp": expire,
        "purpose": "access",
    }
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def decode_access_token(token: str) -> Optional[dict]:
    """Decode and validate a JWT access token."""
    try:
        payload = jwt.decode(
            token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM]
        )
        if payload.get("purpose") != "access":
            return None
        return payload
    except InvalidTokenError:
        return None


def create_email_verify_token(user_id: int, email: str, token_version: int = 1) -> str:
    """Create a 24h signed token for confirming ownership of an email address."""
    now = datetime.now(timezone.utc)
    expire = now + timedelta(hours=EMAIL_VERIFY_EXPIRE_HOURS)
    return jwt.encode(
        {
            "sub": str(user_id),
            "ver": int(token_version),
            "email": email.strip().lower(),
            "iat": int(now.timestamp()),
            "purpose": "email_verify",
            "exp": expire,
        },
        settings.SECRET_KEY,
        algorithm=settings.ALGORITHM,
    )


def decode_email_verify_token(token: str) -> Optional[dict]:
    """Validate an email-verification JWT and return its payload."""
    try:
        payload = jwt.decode(
            token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM]
        )
        if payload.get("purpose") != "email_verify":
            return None
        return payload
    except InvalidTokenError:
        return None
