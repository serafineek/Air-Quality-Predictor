"""Application configuration loaded from environment variables."""

import logging
import os
import secrets
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def _safe_http_url(raw: str, fallback: str) -> str:
    candidate = (raw or "").strip().rstrip("/")
    parsed = urlparse(candidate)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return candidate
    return fallback


class Settings:
    """Application settings with sensible defaults."""

    ENV: str = os.getenv("ENV", "development").strip().lower()
    _raw_secret: str = os.getenv("SECRET_KEY", "").strip()
    SECRET_KEY: str = _raw_secret or secrets.token_hex(32)
    SECRET_KEY_IS_EPHEMERAL: bool = not bool(_raw_secret)
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./data/air_quality.db")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(
        os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440")
    )
    ALGORITHM: str = "HS256"
    CORS_ORIGINS: str = os.getenv(
        "CORS_ORIGINS", "http://localhost:3000,http://localhost:5173,http://localhost:6767"
    )
    # Zapisane modele ML (w Dockerze / Azure lądują na wolumenie; fallback do wbudowanych modeli w obrazie)
    MODELS_DIR: str = os.getenv("MODELS_DIR", "data/models")
    BUNDLED_MODELS_DIR: str = os.getenv("BUNDLED_MODELS_DIR", "/app/bundled_models")
    # Opcjonalny katalog statycznego frontendu (używany w jedno-kontenerowym obrazie Azure)
    STATIC_DIR: str = os.getenv("STATIC_DIR", "").strip()

    # Powiadomienia e-mail: Azure Communication Services (ACS) lub klasyczne SMTP
    ACS_CONNECTION_STRING: str = os.getenv("ACS_CONNECTION_STRING", "").strip()
    ACS_SENDER: str = os.getenv("ACS_SENDER", "").strip()
    SMTP_HOST: str = os.getenv("SMTP_HOST", "").strip()
    SMTP_PORT: int = int(os.getenv("SMTP_PORT", "587"))
    SMTP_USER: str = os.getenv("SMTP_USER", "").strip()
    SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "")
    SMTP_FROM: str = (os.getenv("SMTP_FROM", "") or os.getenv("SMTP_USER", "")).strip()
    SMTP_SECURITY: str = os.getenv("SMTP_SECURITY", "starttls").strip().lower()  # starttls | ssl | none
    RETRAIN_ENABLED: bool = os.getenv("RETRAIN_ENABLED", "true").lower() in ("1", "true", "yes")
    RETRAIN_DAYS: int = int(os.getenv("RETRAIN_DAYS", "7"))
    NOTIFY_TIMEZONE: str = os.getenv("NOTIFY_TIMEZONE", "Europe/Warsaw")
    NOTIFY_MORNING_HOUR: int = int(os.getenv("NOTIFY_MORNING_HOUR", "7"))
    NOTIFY_EVENING_HOUR: int = int(os.getenv("NOTIFY_EVENING_HOUR", "18"))
    ADMIN_EMAILS: str = os.getenv("ADMIN_EMAILS", "")
    APP_URL: str = _safe_http_url(os.getenv("APP_URL", "http://localhost:6767"), "http://localhost:6767")
    NOTIFY_SEND_ENABLED: bool = os.getenv("NOTIFY_SEND_ENABLED", "false").lower() in (
        "1",
        "true",
        "yes",
    )

    @property
    def is_production(self) -> bool:
        return self.ENV in ("prod", "production")

    @property
    def is_weak_secret(self) -> bool:
        low = self.SECRET_KEY.lower()
        return (
            self.SECRET_KEY_IS_EPHEMERAL
            or len(self.SECRET_KEY) < 32
            or "change-this" in low
            or "secret-key" in low
        )

    @property
    def cors_origins_list(self) -> list[str]:
        origins: list[str] = []
        for raw in self.CORS_ORIGINS.split(","):
            url = _safe_http_url(raw, "")
            if not url:
                continue
            if self.is_production and ("localhost" in url or "127.0.0.1" in url):
                continue
            if url not in origins:
                origins.append(url)
        if self.APP_URL and self.APP_URL not in origins:
            if not (self.is_production and ("localhost" in self.APP_URL or "127.0.0.1" in self.APP_URL)):
                origins.append(self.APP_URL)
        return origins

    @property
    def notify_send_enabled(self) -> bool:
        return self.NOTIFY_SEND_ENABLED

    @property
    def admin_emails(self) -> set[str]:
        return {e.strip().lower() for e in self.ADMIN_EMAILS.split(",") if e.strip()}

    @property
    def acs_configured(self) -> bool:
        return bool(self.ACS_CONNECTION_STRING and self.ACS_SENDER)

    @property
    def smtp_direct_configured(self) -> bool:
        return bool(self.SMTP_HOST and self.SMTP_FROM)

    @property
    def smtp_configured(self) -> bool:
        """True gdy skonfigurowano Azure Email (ACS) lub serwer SMTP."""
        return self.acs_configured or self.smtp_direct_configured

    @property
    def mail_provider(self) -> str | None:
        if self.acs_configured:
            return "azure"
        if self.smtp_direct_configured:
            return "smtp"
        return None


settings = Settings()
