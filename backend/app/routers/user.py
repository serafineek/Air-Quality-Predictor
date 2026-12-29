"""User router: profile view, password change, account deletion and notifications."""

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.dependencies import get_current_user
from app.models.training import TrainingRun
from app.models.user import User
from app.schemas.user import (
    AccountDelete,
    NotificationSettings,
    PasswordChange,
    UserProfileUpdate,
    UserResponse,
)
from app.services.auth import (
    create_access_token,
    create_email_verify_token,
    hash_password,
    verify_password,
)
from app.services.mail_settings import load as mail_state
from app.services.model_store import safe_model_path
from app.services.notifications import build_digest, send_digest, send_verification_email
from app.services.openmeteo import OpenMeteoError
from app.services.rate_limit import check_rate_limit

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/user", tags=["User Profile"])


@router.get(
    "/profile",
    response_model=UserResponse,
    summary="Pobierz profil aktualnego użytkownika",
)
def get_profile(current_user: User = Depends(get_current_user)):
    """Return the profile data of the currently authenticated user."""
    check_rate_limit("user_profile", str(current_user.id), max_requests=60, window_seconds=60)
    return current_user


@router.put(
    "/profile",
    response_model=UserResponse,
    summary="Zaktualizuj profil użytkownika (miejscowość)",
)
def update_profile(
    profile_data: UserProfileUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Update or clear user's preferred city and coordinates."""
    check_rate_limit("user_profile_edit", str(current_user.id), max_requests=30, window_seconds=300)
    fields = profile_data.model_fields_set
    clearing = False
    if "city" in fields:
        cleaned = profile_data.city.strip() if profile_data.city else None
        current_user.city = cleaned
        if cleaned is None:
            clearing = True
            current_user.city_latitude = None
            current_user.city_longitude = None
            current_user.notify_enabled = False
            current_user.notify_last_sent = None
    if not clearing and ("city_latitude" in fields or "city_longitude" in fields):
        current_user.city_latitude = profile_data.city_latitude
        current_user.city_longitude = profile_data.city_longitude
        if current_user.city_latitude is None or current_user.city_longitude is None:
            current_user.city = None
            current_user.notify_enabled = False
            current_user.notify_last_sent = None

    db.add(current_user)
    db.commit()
    db.refresh(current_user)

    return current_user


@router.put(
    "/password",
    summary="Zmień hasło aktualnego użytkownika (unieważnia starsze tokeny)",
)
def change_password(
    data: PasswordChange,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Change the password after verifying the current one and rotate token_version."""
    check_rate_limit("password_change", str(current_user.id), max_requests=5, window_seconds=900)
    if not verify_password(data.current_password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Obecne hasło jest nieprawidłowe.",
        )
    if verify_password(data.new_password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nowe hasło musi różnić się od obecnego.",
        )
    current_user.hashed_password = hash_password(data.new_password)
    current_user.token_version += 1
    db.add(current_user)
    db.commit()
    db.refresh(current_user)
    new_token = create_access_token(current_user.id, current_user.token_version, current_user.email)
    return {"access_token": new_token, "token_type": "bearer"}


@router.delete(
    "/account",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Usuń konto bieżącego użytkownika i jego dane",
)
def delete_account(
    data: AccountDelete,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Permanently delete the user account after password confirmation."""
    check_rate_limit("account_delete", str(current_user.id), max_requests=5, window_seconds=900)
    if not verify_password(data.password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nieprawidłowe hasło.",
        )
    # Nie pozwól na usunięcie jedynego administratora, gdy w systemie istnieją inne konta
    # (nigdy nie awansuj automatycznie losowego użytkownika na admina).
    if current_user.is_admin:
        other_admins = (
            db.query(User)
            .filter(User.is_admin.is_(True), User.id != current_user.id)
            .count()
        )
        other_users = db.query(User).filter(User.id != current_user.id).count()
        if other_admins == 0 and other_users > 0:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Nie można usunąć ostatniego konta administratora, gdy w systemie istnieją inne konta.",
            )

    runs = db.query(TrainingRun).filter(TrainingRun.user_id == current_user.id).all()
    for run in runs:
        if run.model_path:
            try:
                safe_model_path(run.model_path).unlink(missing_ok=True)
            except ValueError:
                logger.warning("Pominięto usuwanie ścieżki spoza MODELS_DIR: %s", run.model_path)
        db.delete(run)
    db.delete(current_user)
    db.commit()


def _notification_state(user: User) -> dict:
    return {
        "enabled": user.notify_enabled,
        "period": user.notify_period,
        "email": user.email,
        "email_verified": bool(user.email_verified or user.is_admin),
        "city": user.city,
        "has_city": user.city_latitude is not None and user.city_longitude is not None,
        "smtp_configured": settings.smtp_configured,
        "sending_active": mail_state()["sending_active"],
        "morning_hour": settings.NOTIFY_MORNING_HOUR,
        "evening_hour": settings.NOTIFY_EVENING_HOUR,
    }


@router.get("/notifications", summary="Ustawienia powiadomień e-mail")
def get_notifications(current_user: User = Depends(get_current_user)):
    check_rate_limit("user_notify_read", str(current_user.id), max_requests=60, window_seconds=60)
    return _notification_state(current_user)


@router.put("/notifications", summary="Włącz lub wyłącz codzienny e-mail z prognozą")
def set_notifications(
    data: NotificationSettings,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    check_rate_limit("user_notify_edit", str(current_user.id), max_requests=30, window_seconds=300)
    if data.enabled and (current_user.city_latitude is None or current_user.city_longitude is None):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Najpierw wybierz ulubione miasto w profilu.",
        )
    if (
        data.enabled
        and settings.smtp_configured
        and not (current_user.email_verified or current_user.is_admin)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Najpierw potwierdź swój adres e-mail linkiem w sekcji powiadomień.",
        )
    current_user.notify_enabled = data.enabled
    current_user.notify_period = data.period
    db.add(current_user)
    db.commit()
    db.refresh(current_user)
    return _notification_state(current_user)


@router.post("/notifications/request-verify", summary="Wyślij link potwierdzający adres e-mail")
async def request_email_verification(current_user: User = Depends(get_current_user)):
    check_rate_limit("email_verify_send", str(current_user.id), max_requests=2, window_seconds=900)
    # Globalny bezpiecznik przed spamowaniem przez SMTP serwera
    check_rate_limit("email_verify_global", "global", max_requests=50, window_seconds=3600)
    if current_user.email_verified or current_user.is_admin:
        return {"already_verified": True, "sent_to": current_user.email}
    if not settings.smtp_configured or not mail_state()["sending_active"]:
        raise HTTPException(
            status_code=503,
            detail="Wysyłka e-mail nie jest obecnie aktywna na serwerze.",
        )
    token = create_email_verify_token(current_user.id, current_user.email, current_user.token_version)
    try:
        await send_verification_email(current_user, token)
    except Exception as exc:  # noqa: BLE001 - błędy SMTP lub Azure Communication Services
        logger.warning("Mail error sending verification email to user %s: %s", current_user.id, exc)
        raise HTTPException(
            status_code=502,
            detail="Usługa poczty odrzuciła wysyłkę. Spróbuj ponownie później.",
        )
    return {"already_verified": False, "sent_to": current_user.email}


@router.get("/notifications/preview", summary="Podgląd e-maila (bez wysyłania)")
async def preview_notification(
    current_user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    check_rate_limit("notify_preview", str(current_user.id), max_requests=15, window_seconds=300)
    try:
        digest = await build_digest(current_user, db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OpenMeteoError:
        raise HTTPException(status_code=502, detail="Nie udało się pobrać prognozy z Open-Meteo.")
    return digest


@router.post("/notifications/test", summary="Wyślij e-mail testowy teraz")
async def test_notification(
    current_user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    check_rate_limit("notify_test", str(current_user.id), max_requests=3, window_seconds=900)
    if not settings.smtp_configured:
        raise HTTPException(
            status_code=503,
            detail="Wysyłka e-mail nie jest skonfigurowana.",
        )
    if not mail_state()["sending_active"]:
        raise HTTPException(
            status_code=503,
            detail="Wysyłka jest wyłączona przez administratora.",
        )
    if not (current_user.email_verified or current_user.is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Najpierw potwierdź swój adres e-mail linkiem w sekcji powiadomień.",
        )
    try:
        await send_digest(current_user, db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OpenMeteoError:
        raise HTTPException(status_code=502, detail="Nie udało się pobrać prognozy z Open-Meteo.")
    except Exception as exc:  # noqa: BLE001 - błędy SMTP lub Azure Communication Services
        logger.warning("Mail error sending test digest to user %s: %s", current_user.id, exc)
        raise HTTPException(
            status_code=502,
            detail="Usługa poczty odrzuciła wysyłkę. Sprawdź konfigurację ACS / SMTP.",
        )
    return {"sent_to": current_user.email}
