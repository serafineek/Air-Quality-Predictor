"""Globalny przełącznik wysyłki alertów (admin); SMTP nadal tylko z ENV."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import settings

_FILENAME = "mail_notifications.json"


def _path() -> Path:
    path = Path(settings.MODELS_DIR).parent / _FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load() -> dict:
    env_on = settings.NOTIFY_SEND_ENABLED
    try:
        data = json.loads(_path().read_text())
    except (OSError, ValueError, json.JSONDecodeError):
        data = {}
    admin_on = bool(data.get("sending_enabled", False))
    return {
        "smtp_configured": settings.smtp_configured,
        "env_send_enabled": env_on,
        "admin_sending_enabled": admin_on,
        "sending_active": settings.smtp_configured and (env_on or admin_on),
    }


def set_admin_sending(enabled: bool) -> dict:
    path = _path()
    path.write_text(json.dumps({"sending_enabled": bool(enabled)}))
    return load()