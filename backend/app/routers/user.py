"""User router: profile view and update endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependencies import get_current_user
from app.models.user import User
from app.config import settings
from app.schemas.user import NotificationSettings, PasswordChange, UserResponse, UserProfileUpdate
from app.services.mail_settings import load as mail_state
from app.services.notifications import build_digest, send_digest
from app.services.openmeteo import OpenMeteoError
from app.services.auth import hash_password, verify_password

router = APIRouter(prefix="/api/user", tags=["User Profile"])


@router.get(
    "/profile",
    response_model=UserResponse,
    summary="Pobierz profil aktualnego użytkownika",
)
def get_profile(current_user: User = Depends(get_current_user)):
    """Return the profile data of the currently authenticated user."""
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
    """Update user's preferred city and coordinates."""
    if profile_data.city is not None:
        current_user.city = profile_data.city.strip() if profile_data.city else None
    if profile_data.city_latitude is not None:
        current_user.city_latitude = profile_data.city_latitude
    if profile_data.city_longitude is not None:
        current_user.city_longitude = profile_data.city_longitude

    db.add(current_user)
    db.commit()
    db.refresh(current_user)

    return current_user


@router.put(
    "/password",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Zmień hasło aktualnego użytkownika",
)
def change_password(
    data: PasswordChange,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Change the password after verifying the current one."""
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
    db.add(current_user)
    db.commit()


def _notification_state(user: User) -> dict:
    return {
        "enabled": user.notify_enabled,
        "period": user.notify_period,
        "email": user.email,
        "city": user.city,
        "has_city": user.city_latitude is not None and user.city_longitude is not None,
        "smtp_configured": settings.smtp_configured,
        "sending_active": mail_state()["sending_active"],
        "morning_hour": settings.NOTIFY_MORNING_HOUR,
        "evening_hour": settings.NOTIFY_EVENING_HOUR,
    }


@router.get("/notifications", summary="Ustawienia powiadomień e-mail")
def get_notifications(current_user: User = Depends(get_current_user)):
    return _notification_state(current_user)


@router.put("/notifications", summary="Włącz lub wyłącz codzienny e-mail z prognozą")
def set_notifications(
    data: NotificationSettings,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if data.enabled and (current_user.city_latitude is None or current_user.city_longitude is None):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Najpierw wybierz ulubione miasto w profilu.",
        )
    current_user.notify_enabled = data.enabled
    current_user.notify_period = data.period
    current_user.notify_last_sent = None
    db.add(current_user)
    db.commit()
    db.refresh(current_user)
    return _notification_state(current_user)


@router.get("/notifications/preview", summary="Podgląd e-maila (bez wysyłania)")
async def preview_notification(
    current_user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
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
    if not settings.smtp_configured:
        raise HTTPException(
            status_code=503,
            detail="Wysyłka e-mail nie jest skonfigurowana. Ustaw zmienne SMTP_* (krótka instrukcja w docs/powiadomienia-email-smtp.md).",
        )
    if not mail_state()["sending_active"]:
        raise HTTPException(
            status_code=503,
            detail="Wysyłka jest wyłączona. Administrator musi włączyć ją w ustawieniach poczty lub NOTIFY_SEND_ENABLED.",
        )
    try:
        await send_digest(current_user, db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OpenMeteoError:
        raise HTTPException(status_code=502, detail="Nie udało się pobrać prognozy z Open-Meteo.")
    except OSError as exc:
        raise HTTPException(status_code=502, detail=f"Serwer poczty odrzucił wysyłkę: {exc}")
    return {"sent_to": current_user.email}
