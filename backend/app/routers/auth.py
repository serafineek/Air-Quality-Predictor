"""Authentication router: registration, login, logout and email verification."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.dependencies import get_current_user
from app.models.user import User
from app.schemas.user import EmailVerifyRequest, Token, UserCreate, UserLogin, UserResponse
from app.services.auth import (
    DUMMY_PASSWORD_HASH,
    create_access_token,
    decode_email_verify_token,
    hash_password,
    verify_password,
)
from app.services.rate_limit import check_rate_limit, rate_limit

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=Token,
    status_code=status.HTTP_201_CREATED,
    summary="Rejestracja nowego użytkownika",
    dependencies=[Depends(rate_limit("auth_register", max_requests=5, window_seconds=900))],
)
def register(user_data: UserCreate, db: Session = Depends(get_db)):
    """Register a new user account."""
    normalized_email = user_data.email.strip().lower()
    if db.query(User).filter(User.email == normalized_email).first():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Konto z tym adresem e-mail lub nazwą użytkownika już istnieje.",
        )

    if db.query(User).filter(User.username == user_data.username).first():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Konto z tym adresem e-mail lub nazwą użytkownika już istnieje.",
        )

    # Pierwsze konto w pustej bazie dostaje rolę admina (z kontrolą wyścigu po commit).
    # Adresy z ADMIN_EMAILS dostają rolę dopiero PO kryptograficznej weryfikacji e-maila
    # (chyba że środowisko lokalne nie ma skonfigurowanego SMTP).
    is_first = db.query(User).count() == 0
    auto_admin_dev = (
        not settings.is_production
        and not settings.smtp_configured
        and normalized_email in settings.admin_emails
    )
    grant_now = is_first or auto_admin_dev

    new_user = User(
        email=normalized_email,
        username=user_data.username,
        hashed_password=hash_password(user_data.password),
        token_version=1,
        is_admin=grant_now,
        email_verified=grant_now,
    )
    db.add(new_user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Konto z tym adresem e-mail lub nazwą użytkownika już istnieje.",
        ) from None
    db.refresh(new_user)

    # Zabezpieczenie przed wyścigiem jednoczesnej rejestracji dwóch „pierwszych” kont.
    if is_first and not auto_admin_dev:
        min_id = db.query(func.min(User.id)).scalar()
        if min_id is not None and new_user.id != min_id:
            new_user.is_admin = False
            new_user.email_verified = False
            db.add(new_user)
            db.commit()
            db.refresh(new_user)

    access_token = create_access_token(new_user.id, new_user.token_version, new_user.email)

    return Token(
        access_token=access_token,
        user=UserResponse.model_validate(new_user),
    )


@router.post(
    "/login",
    response_model=Token,
    summary="Logowanie użytkownika",
    dependencies=[Depends(rate_limit("auth_login", max_requests=10, window_seconds=300))],
)
def login(credentials: UserLogin, db: Session = Depends(get_db)):
    """Authenticate a user and return a JWT token."""
    normalized_email = credentials.email.strip().lower()
    # Dodatkowy limit per konto (chroni przed rozproszonym zgadywaniem hasła).
    check_rate_limit("auth_login_account", normalized_email, max_requests=10, window_seconds=900)

    user = db.query(User).filter(User.email == normalized_email).first()
    if user is None:
        # Stały czas odpowiedzi (dummy bcrypt) - utrudnia enumerację zarejestrowanych kont.
        verify_password(credentials.password, DUMMY_PASSWORD_HASH)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Nieprawidłowy email lub hasło",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not verify_password(credentials.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Nieprawidłowy email lub hasło",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(user.id, user.token_version, user.email)

    return Token(
        access_token=access_token,
        user=UserResponse.model_validate(user),
    )


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Wylogowanie z unieważnieniem aktywnych tokenów JWT",
)
def logout(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Invalidate all previously issued JWTs for the current user."""
    current_user.token_version += 1
    db.add(current_user)
    db.commit()


@router.post(
    "/verify-email",
    summary="Potwierdź adres e-mail tokenem z wiadomości (POST)",
    dependencies=[Depends(rate_limit("auth_verify", max_requests=20, window_seconds=300))],
)
def verify_email(
    body: EmailVerifyRequest,
    db: Session = Depends(get_db),
):
    payload = decode_email_verify_token(body.token)
    if not payload or not payload.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Link potwierdzający jest nieprawidłowy lub wygasł.",
        )
    try:
        user_id = int(payload["sub"])
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Link potwierdzający jest nieprawidłowy lub wygasł.",
        )
    user = db.query(User).filter(User.id == user_id).first()
    if (
        not user
        or user.email.lower() != str(payload.get("email", "")).lower()
        or payload.get("ver") != user.token_version
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Link potwierdzający nie pasuje do tego konta lub wygasł.",
        )
    changed = False
    if not user.email_verified:
        user.email_verified = True
        changed = True
    # Dopiero po potwierdzeniu własności skrzynki adres z ADMIN_EMAILS dostaje rolę admina.
    if user.email.lower() in settings.admin_emails and not user.is_admin:
        user.is_admin = True
        changed = True
    if changed:
        db.add(user)
        db.commit()
    return {"verified": True, "email": user.email, "is_admin": bool(user.is_admin)}
