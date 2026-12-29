"""Schemas for model training and prediction."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Algorithm = Literal[
    "xgboost",
    "lightgbm",
    "hist_gradient_boosting",
    "stacking",
    "mlp",
    "random_forest",
    "gradient_boosting",
    "decision_tree",
    "rnn",
    "birnn",
    "lstm",
    "bilstm",
    "gru",
    "bigru",
]


class ModelSpec(BaseModel):
    algorithm: Algorithm
    params: dict[str, float | int | None] = Field(default_factory=dict)


class TrainRequest(BaseModel):
    city: str | None = Field(None, max_length=255)
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    # Puste = stały, dostrojony zestaw modeli (DEFAULT_MODELS).
    models: list[ModelSpec] = Field(default_factory=list, max_length=14)

    @field_validator("models")
    @classmethod
    def algorithms_must_be_unique(cls, models: list[ModelSpec]) -> list[ModelSpec]:
        names = [m.algorithm for m in models]
        if len(names) != len(set(names)):
            raise ValueError("Każdy algorytm można wybrać tylko raz.")
        return models


class Metrics(BaseModel):
    accuracy: float
    balanced_accuracy: float | None = None
    precision: float
    recall: float
    f1: float
    auc: float | None = None
    cv_f1_mean: float | None = None
    cv_f1_std: float | None = None


class ModelResult(BaseModel):
    algorithm: str
    label: str
    params: dict[str, Any]
    metrics: Metrics
    feature_importance: dict[str, float]
    details: dict[str, Any] | None = None
    seconds: float | None = None


class DatasetInfo(BaseModel):
    n_samples: int
    n_train: int
    n_test: int
    period_start: str
    period_end: str
    class_distribution: dict[str, int]
    n_features: int | None = None
    train_end: str | None = None
    test_start: str | None = None
    years: float | None = None
    split: str | None = None
    baseline_accuracy: float | None = None
    class_distribution_test: dict[str, int] | None = None


class TrainingBatchResponse(BaseModel):
    batch_id: str
    created_at: datetime
    city: str | None = None
    latitude: float
    longitude: float
    dataset: DatasetInfo
    models: list[ModelResult]
    best_algorithm: str


class PredictRequest(BaseModel):
    temperature: float = Field(..., ge=-60, le=60, description="°C")
    humidity: float = Field(..., ge=0, le=100, description="%")
    wind_speed: float = Field(..., ge=0, le=200, description="km/h")
    pressure: float = Field(..., ge=850, le=1100, description="hPa")
    wind_direction: float | None = Field(None, ge=0, le=360, description="stopnie")
    precipitation: float | None = Field(None, ge=0, le=500, description="mm/h")
    cloud_cover: float | None = Field(None, ge=0, le=100, description="%")
    algorithm: Algorithm | None = None


class Contribution(BaseModel):
    feature: str
    label: str | None = None
    unit: str | None = None
    value: float | None = None
    baseline: float | None = None
    effect: float


class TrainJob(BaseModel):
    job_id: str
    status: Literal["running", "done", "error"]
    progress: float = 0.0
    message: str = ""
    error: str | None = None


class PredictResponse(BaseModel):
    shap: dict[str, Any] | None = None
    algorithm: str
    algorithm_label: str
    predicted_class: str
    predicted_key: str
    probabilities: dict[str, float]
    contributions: list[Contribution]
    trained_for: str | None = None
