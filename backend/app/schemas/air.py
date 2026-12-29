"""Schemas for live air quality data."""

from pydantic import BaseModel, ConfigDict


class AirLevel(BaseModel):
    index: int
    key: str
    label: str


class AirThresholds(BaseModel):
    good_max: float
    moderate_max: float


class CurrentAirResponse(BaseModel):
    time: str | None = None
    temperature: float | None = None
    humidity: float | None = None
    wind_speed: float | None = None
    pressure: float | None = None
    pm2_5: float | None = None
    pm10: float | None = None
    no2: float | None = None
    european_aqi: float | None = None
    station: str | None = None
    station_distance_km: float | None = None
    level: AirLevel | None = None
    thresholds: AirThresholds
    source: str


class ForecastModelOut(BaseModel):
    predicted_class: str
    predicted_key: str
    probabilities: dict[str, float]


class ForecastDay(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    date: str
    temp_min: float | None = None
    temp_max: float | None = None
    temperature: float | None = None
    humidity: float | None = None
    wind_speed: float | None = None
    pressure: float | None = None
    precipitation: float | None = None
    weather_code: int | None = None
    cams_pm2_5: float | None = None
    cams_level: AirLevel | None = None
    model: ForecastModelOut | None = None
    horizon: int | None = None  # ile dni naprzód prognozuje model dobowy (1-5)
    uses_history: bool = False
    model_source: str | None = None  # np. daily_ensemble
    offline_accuracy: float | None = None  # trafność offline (test 2024) dla tego horyzontu
    model_note: str | None = None  # gdy brak prognozy klasy (np. dzień 6+)


class ForecastModelInfo(BaseModel):
    algorithm: str
    algorithm_label: str
    trained_for: str | None = None


class ForecastHistory(BaseModel):
    station: str
    distance_km: float
    last: str


class ShortTermForecast(BaseModel):
    horizon_hours: int
    time: str
    base_time: str | None = None
    model: ForecastModelOut
    offline_accuracy: float | None = None


class ForecastResponse(BaseModel):
    days: list[ForecastDay]
    short_term: list[ShortTermForecast] = []
    history: ForecastHistory | None = None
    model: ForecastModelInfo | None = None
    source: str



class RegionAir(BaseModel):
    name: str
    city: str
    latitude: float
    longitude: float
    pm2_5: float | None = None
    pm10: float | None = None
    no2: float | None = None
    o3: float | None = None
    aqi: float | None = None
    measured: bool = False
    level: AirLevel | None = None


class RegionsResponse(BaseModel):
    regions: list[RegionAir]
    time: str | None = None
    thresholds: AirThresholds
    source: str
