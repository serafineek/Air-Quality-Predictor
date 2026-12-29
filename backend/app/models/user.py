"""User ORM model."""

from datetime import datetime, timezone

from sqlalchemy import Boolean, Integer, String, DateTime, Float
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    """Registered user of the Air Quality Predictor system."""

    __tablename__ = "users"
    __table_args__ = {"sqlite_autoincrement": True}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    username: Mapped[str] = mapped_column(
        String(100), unique=True, index=True, nullable=False
    )
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    token_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    city: Mapped[str | None] = mapped_column(String(255), nullable=True, default=None)
    city_latitude: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    city_longitude: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    # Codzienny e-mail z prognozą dla ulubionego miasta
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    email_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    notify_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    notify_period: Mapped[str] = mapped_column(String(10), default="evening", nullable=False)
    notify_last_sent: Mapped[str | None] = mapped_column(String(20), nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utc_now, nullable=False
    )

    def __repr__(self) -> str:
        return f"<User(id={self.id}, username='{self.username}', email='{self.email}')>"
