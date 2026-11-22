"""ORM model for a single trained classifier (one row per algorithm in a training batch)."""

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class TrainingRun(Base):
    """A trained model with its parameters, metrics and the path of the saved file."""

    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), index=True, nullable=False
    )
    # Modele wytrenowane jednym kliknięciem współdzielą batch_id.
    batch_id: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    algorithm: Mapped[str] = mapped_column(String(32), nullable=False)
    city: Mapped[str | None] = mapped_column(String(255), nullable=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    params: Mapped[dict] = mapped_column(JSON, nullable=False)
    metrics: Mapped[dict] = mapped_column(JSON, nullable=False)
    feature_importance: Mapped[dict] = mapped_column(JSON, nullable=False)
    dataset_info: Mapped[dict] = mapped_column(JSON, nullable=False)
    # Szczegóły oceny (macierz pomyłek, ROC, walidacja, wyniki miesięczne) do wykresów.
    details: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    model_path: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )
