"""Application configuration loaded from environment variables."""

import secrets
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application settings with sensible defaults."""

    SECRET_KEY: str = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./data/air_quality.db")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(
        os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440")
    )
    ALGORITHM: str = "HS256"
    # Zapisane modele ML (w Dockerze ląduje na wolumenie backend-data)
    MODELS_DIR: str = os.getenv("MODELS_DIR", "data/models")

    # Powiadomienia e-mail (puste SMTP_HOST = wysyłka wyłączona, podgląd nadal działa)
    SMTP_HOST: str = os.getenv("SMTP_HOST", "")
    SMTP_PORT: int = int(os.getenv("SMTP_PORT", "587"))
    SMTP_USER: str = os.getenv("SMTP_USER", "")
    SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "")
    SMTP_FROM: str = os.getenv("SMTP_FROM", "") or os.getenv("SMTP_USER", "")
    SMTP_SECURITY: str = os.getenv("SMTP_SECURITY", "starttls")  # starttls | ssl | none
    RETRAIN_ENABLED: bool = os.getenv("RETRAIN_ENABLED", "true").lower() in ("1", "true", "yes")
    RETRAIN_DAYS: int = int(os.getenv("RETRAIN_DAYS", "7"))
    NOTIFY_TIMEZONE: str = os.getenv("NOTIFY_TIMEZONE", "Europe/Warsaw")
    NOTIFY_MORNING_HOUR: int = int(os.getenv("NOTIFY_MORNING_HOUR", "7"))
    NOTIFY_EVENING_HOUR: int = int(os.getenv("NOTIFY_EVENING_HOUR", "18"))
    # Adresy e-mail kont administratorów (oddzielone przecinkami). Gdy nikt nie jest adminem,
    # administratorem zostaje najstarsze konto.
    ADMIN_EMAILS: str = os.getenv("ADMIN_EMAILS", "")
    APP_URL: str = os.getenv("APP_URL", "http://localhost:6767")
    # True = automatyczna wysyłka dozwolona (wymaga też SMTP_* i opcjonalnie przełącznika admina)
    NOTIFY_SEND_ENABLED: bool = os.getenv("NOTIFY_SEND_ENABLED", "false").lower() in (
        "1",
        "true",
        "yes",
    )

    @property
    def notify_send_enabled(self) -> bool:
        return self.NOTIFY_SEND_ENABLED

    @property
    def admin_emails(self) -> set[str]:
        return {e.strip().lower() for e in self.ADMIN_EMAILS.split(",") if e.strip()}

    @property
    def smtp_configured(self) -> bool:
        return bool(self.SMTP_HOST and self.SMTP_FROM)


settings = Settings()
