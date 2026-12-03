"""Ustawienia administratora (bez sekretów SMTP w odpowiedziach)."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.dependencies import get_admin_user
from app.models.user import User
from app.services import mail_settings

router = APIRouter(prefix="/api/admin", tags=["Administrator"])


class MailToggle(BaseModel):
    sending_enabled: bool


@router.get("/mail", summary="Konfiguracja wysyłki alertów e-mail")
def get_mail_settings(current_user: User = Depends(get_admin_user)):
    return mail_settings.load()


@router.put("/mail", summary="Włącz lub wyłącz wysyłkę (wymaga SMTP w ENV)")
def set_mail_settings(
    body: MailToggle, current_user: User = Depends(get_admin_user)
):
    return mail_settings.set_admin_sending(body.sending_enabled)