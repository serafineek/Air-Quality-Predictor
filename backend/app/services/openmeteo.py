"""Open-Meteo client: live weather + air quality and historical training data."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import date, timedelta

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = "temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m"
# Dodatkowe zmienne używane przez modele (kierunek wiatru, opady, zachmurzenie).
CORE_EXTENDED_VARS = WEATHER_VARS + ",wind_direction_10m,precipitation,cloud_cover"
EXTENDED_WEATHER_VARS = CORE_EXTENDED_VARS + ",boundary_layer_height,shortwave_radiation"

CURRENT_TTL_SECONDS = 600
TRAINING_TTL_SECONDS = 6 * 3600
FORECAST_TTL_SECONDS = 1800
REGIONS_TTL_SECONDS = 600
FORECAST_DAYS = 10
# Prognoza stężeń CAMS jest dostępna tylko na kilka dni do przodu.
AIR_FORECAST_DAYS = 5
# Archiwum pogody ma kilkudniowe opóźnienie – kończymy okno danych kilka dni wstecz.
ARCHIVE_LAG_DAYS = 6
TRAINING_YEARS = 3
MAX_YEARS = 5
CHUNK_DAYS = 365
FORECAST_PAST_DAYS = 2  # potrzebne do średnich z poprzednich godzin w pierwszych godzinach prognozy
MIN_ROWS = 500


class OpenMeteoError(Exception):
    """Raised when Open-Meteo cannot be reached or returns unusable data."""


MAX_CACHE_ENTRIES = 512
_cache: dict[tuple, tuple[float, object]] = {}


def _cache_get(key: tuple, ttl: int):
    entry = _cache.get(key)
    if entry and time.monotonic() - entry[0] < ttl:
        return entry[1]
    if entry:
        _cache.pop(key, None)
    return None


def _cache_set(key: tuple, value: object) -> None:
    now = time.monotonic()
    if len(_cache) >= MAX_CACHE_ENTRIES:
        expired = [k for k, (ts, _) in _cache.items() if now - ts > TRAINING_TTL_SECONDS]
        for k in expired:
            _cache.pop(k, None)
        if len(_cache) >= MAX_CACHE_ENTRIES:
            oldest = sorted(_cache.items(), key=lambda kv: kv[1][0])[: MAX_CACHE_ENTRIES // 4]
            for k, _ in oldest:
                _cache.pop(k, None)
    _cache[key] = (now, value)


async def _get_json(client: httpx.AsyncClient, url: str, params: dict) -> dict:
    try:
        response = await client.get(url, params=params)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise OpenMeteoError(f"{url}: {exc}") from exc


async def fetch_air_for_points(points: list[tuple[float, float]]) -> list[dict]:
    """Current air quality for many points in one request (cached for 10 minutes).

    Open-Meteo accepts comma-separated coordinates and returns a list in the same order.
    """
    key = ("air-points", tuple((round(lat, 2), round(lon, 2)) for lat, lon in points))
    cached = _cache_get(key, REGIONS_TTL_SECONDS)
    if cached is not None:
        return cached  # type: ignore[return-value]

    async with httpx.AsyncClient(timeout=15.0) as client:
        data = await _get_json(
            client,
            AIR_QUALITY_URL,
            {
                "latitude": ",".join(str(lat) for lat, _ in points),
                "longitude": ",".join(str(lon) for _, lon in points),
                "current": "pm2_5,pm10,nitrogen_dioxide,ozone,european_aqi",
                "timezone": "auto",
            },
        )

    items = data if isinstance(data, list) else [data]
    if len(items) != len(points):
        raise OpenMeteoError("Open-Meteo zwróciło inną liczbę punktów niż zapytano.")

    result = []
    for item in items:
        current = (item or {}).get("current") or {}
        result.append(
            {
                "time": current.get("time"),
                "pm2_5": current.get("pm2_5"),
                "pm10": current.get("pm10"),
                "no2": current.get("nitrogen_dioxide"),
                "o3": current.get("ozone"),
                "aqi": current.get("european_aqi"),
            }
        )
    _cache_set(key, result)
    return result


async def fetch_current(lat: float, lon: float) -> dict:
    """Current weather and air quality for a point (cached for 10 minutes)."""
    key = ("current", round(lat, 2), round(lon, 2))
    cached = _cache_get(key, CURRENT_TTL_SECONDS)
    if cached is not None:
        return cached  # type: ignore[return-value]

    async with httpx.AsyncClient(timeout=10.0) as client:
        weather, air = await asyncio.gather(
            _get_json(
                client,
                FORECAST_URL,
                {"latitude": lat, "longitude": lon, "current": WEATHER_VARS, "timezone": "auto"},
            ),
            _get_json(
                client,
                AIR_QUALITY_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "current": "pm10,pm2_5,nitrogen_dioxide,european_aqi",
                    "timezone": "auto",
                },
            ),
        )

    w = weather.get("current") or {}
    a = air.get("current") or {}
    result = {
        "time": a.get("time") or w.get("time"),
        "temperature": w.get("temperature_2m"),
        "humidity": w.get("relative_humidity_2m"),
        "wind_speed": w.get("wind_speed_10m"),
        "pressure": w.get("surface_pressure"),
        "pm2_5": a.get("pm2_5"),
        "pm10": a.get("pm10"),
        "no2": a.get("nitrogen_dioxide"),
        "european_aqi": a.get("european_aqi"),
    }
    _cache_set(key, result)
    return result


def _chunk_frame(weather: dict, air: dict) -> pd.DataFrame:
    """Merge one chunk of hourly weather and air quality into a DataFrame (gaps stay NaN)."""
    w = weather.get("hourly") or {}
    a = air.get("hourly") or {}
    if not w.get("time") or not a.get("time"):
        raise OpenMeteoError("Open-Meteo nie zwróciło danych godzinowych.")

    weather_df = pd.DataFrame(
        {
            "time": pd.to_datetime(w["time"]),
            "temperature": w.get("temperature_2m"),
            "humidity": w.get("relative_humidity_2m"),
            "pressure": w.get("surface_pressure"),
            "wind_speed": w.get("wind_speed_10m"),
            "wind_direction": w.get("wind_direction_10m"),
            "precipitation": w.get("precipitation"),
            "cloud_cover": w.get("cloud_cover"),
            "boundary_layer_height": w.get("boundary_layer_height"),
            "shortwave_radiation": w.get("shortwave_radiation"),
        }
    )
    air_df = pd.DataFrame(
        {
            "time": pd.to_datetime(a["time"]),
            "pm2_5": a.get("pm2_5"),
            "pm10": a.get("pm10"),
            "no2": a.get("nitrogen_dioxide"),
        }
    )
    return weather_df.merge(air_df, on="time", how="inner")


def _chunk_ranges(start: date, end: date) -> list[tuple[date, date]]:
    ranges = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=CHUNK_DAYS - 1), end)
        ranges.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return ranges


async def fetch_history_frame(
    lat: float, lon: float, years: int = TRAINING_YEARS
) -> pd.DataFrame:
    """Hourly weather + PM2.5/PM10 for the last `years` years (cached for 6 hours).

    The data is requested in 12-month chunks. A chunk for which the air quality service has
    no data (older years may be missing) is skipped, so the result can be shorter than asked.
    """
    years = max(1, min(int(years), MAX_YEARS))
    end = date.today() - timedelta(days=ARCHIVE_LAG_DAYS)
    start = end - timedelta(days=CHUNK_DAYS * years - 1)
    key = ("history", round(lat, 2), round(lon, 2), end.isoformat(), years)
    cached = _cache_get(key, TRAINING_TTL_SECONDS)
    if cached is not None:
        return cached  # type: ignore[return-value]

    frames: list[pd.DataFrame] = []
    async with httpx.AsyncClient(timeout=90.0) as client:
        for chunk_start, chunk_end in _chunk_ranges(start, end):
            common = {
                "latitude": lat,
                "longitude": lon,
                "start_date": chunk_start.isoformat(),
                "end_date": chunk_end.isoformat(),
                "timezone": "auto",
            }
            weather, air = await asyncio.gather(
                _get_json(client, ARCHIVE_URL, {**common, "hourly": EXTENDED_WEATHER_VARS}),
                _get_json(client, AIR_QUALITY_URL, {**common, "hourly": "pm2_5,pm10,nitrogen_dioxide"}),
                return_exceptions=True,
            )
            if isinstance(weather, Exception):
                raise OpenMeteoError(f"archiwum pogody: {weather}")
            if isinstance(air, Exception):
                logger.warning(
                    "Brak danych jakości powietrza dla %s – %s: %s", chunk_start, chunk_end, air
                )
                continue
            try:
                frames.append(_chunk_frame(weather, air))
            except OpenMeteoError as exc:
                logger.warning("Pusty fragment %s – %s: %s", chunk_start, chunk_end, exc)

    if not frames:
        raise OpenMeteoError("Open-Meteo nie zwróciło danych jakości powietrza dla tego punktu.")

    frame = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("time")
        .sort_values("time")
        .reset_index(drop=True)
    )
    for column in frame.columns.drop("time"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    complete = frame.dropna(subset=["temperature", "humidity", "pressure", "wind_speed", "pm2_5"])
    if len(complete) < MIN_ROWS:
        raise OpenMeteoError(
            f"Za mało kompletnych pomiarów ({len(complete)}, potrzeba min. {MIN_ROWS})."
        )
    _cache_set(key, frame)
    return frame


# Zgodność ze starą nazwą.
fetch_training_frame = fetch_history_frame


def _air_pm_chunk(air: dict) -> pd.DataFrame:
    hourly = air.get("hourly") or {}
    if not hourly.get("time"):
        raise OpenMeteoError("Open-Meteo nie zwróciło czasu dla jakości powietrza.")
    return pd.DataFrame(
        {
            "time": pd.to_datetime(hourly["time"]),
            "cams_pm2_5": hourly.get("pm2_5"),
        }
    )


async def fetch_cams_hourly_range(
    lat: float, lon: float, start: date, end: date
) -> pd.DataFrame:
    """Archiwum PM2.5 z modelu CAMS (osobno od pomiaru GIOŚ)."""
    key = ("cams", round(lat, 2), round(lon, 2), start.isoformat(), end.isoformat())
    cached = _cache_get(key, TRAINING_TTL_SECONDS)
    if cached is not None:
        return cached  # type: ignore[return-value]

    frames: list[pd.DataFrame] = []
    async with httpx.AsyncClient(timeout=90.0) as client:
        for chunk_start, chunk_end in _chunk_ranges(start, end):
            common = {
                "latitude": lat,
                "longitude": lon,
                "start_date": chunk_start.isoformat(),
                "end_date": chunk_end.isoformat(),
                "timezone": "Etc/GMT-1",  # baza GIOŚ+ERA5 (extended_training.csv) używa stałego UTC+1
                "hourly": "pm2_5",
            }
            try:
                air = await _get_json(client, AIR_QUALITY_URL, common)
                frames.append(_air_pm_chunk(air))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Brak CAMS %s – %s: %s", chunk_start, chunk_end, exc)

    if not frames:
        raise OpenMeteoError("Nie udało się pobrać archiwum CAMS dla tego okresu.")
    frame = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("time")
        .sort_values("time")
        .reset_index(drop=True)
    )
    frame["cams_pm2_5"] = pd.to_numeric(frame["cams_pm2_5"], errors="coerce")
    _cache_set(key, frame)
    return frame


async def attach_cams_column(frame: pd.DataFrame, lat: float, lon: float) -> pd.DataFrame:
    """Dołącza kolumnę cams_pm2_5; przy błędzie API zwraca ramkę bez zmian."""
    if frame.empty:
        return frame
    times = pd.to_datetime(frame["time"])
    start = times.min().date()
    end = times.max().date()
    try:
        cams = await fetch_cams_hourly_range(lat, lon, start, end)
    except OpenMeteoError as exc:
        logger.warning("Pomijam kolumnę CAMS w korelacjach: %s", exc)
        return frame
    out = frame.copy()
    out["time"] = times
    merged = out.merge(cams, on="time", how="left")
    merged["cams_pm2_5_source"] = "model CAMS (archiwum Open-Meteo)"
    return merged


async def fetch_forecast(lat: float, lon: float, days: int = FORECAST_DAYS) -> dict:
    """Hourly weather forecast plus (best effort) the CAMS PM2.5 forecast, cached 30 min.

    The weather forecast is required; if only the air quality part fails we still
    return the weather so the app can show model predictions without CAMS.
    """
    key = ("forecast", round(lat, 2), round(lon, 2), days)
    cached = _cache_get(key, FORECAST_TTL_SECONDS)
    if cached is not None:
        return cached  # type: ignore[return-value]

    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": EXTENDED_WEATHER_VARS + ",weather_code",
        "past_days": FORECAST_PAST_DAYS,
        "forecast_days": days,
        "timezone": "auto",
    }

    async def weather_call(client: httpx.AsyncClient) -> dict:
        try:
            return await _get_json(client, FORECAST_URL, weather_params)
        except OpenMeteoError:
            # Dodatkowe zmienne (warstwa mieszania, promieniowanie) są opcjonalne: bez nich też liczymy.
            fallback = {**weather_params, "hourly": CORE_EXTENDED_VARS + ",weather_code"}
            return await _get_json(client, FORECAST_URL, fallback)

    async with httpx.AsyncClient(timeout=20.0) as client:
        weather, air = await asyncio.gather(
            weather_call(client),
            _get_json(
                client,
                AIR_QUALITY_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "hourly": "pm2_5,pm10,nitrogen_dioxide",
                    "past_days": 21,  # adaptacyjny debiasing CAMS z 21 dób (model dobowy)
                    "forecast_days": AIR_FORECAST_DAYS,
                    "timezone": "auto",
                },
            ),
            return_exceptions=True,
        )

    if isinstance(weather, Exception):
        raise OpenMeteoError(f"forecast: {weather}")
    if isinstance(air, Exception):
        logger.warning("CAMS forecast unavailable: %s", air)
        air = None

    result = {"weather": weather, "air": air}
    _cache_set(key, result)
    return result


async def fetch_air_forecast_for_points(
    points: list[tuple[float, float]], forecast_days: int = AIR_FORECAST_DAYS
) -> list[dict]:
    """Godzinowa prognoza CAMS (PM2.5/PM10/NO2) dla wielu punktów jednym żądaniem
    (kesz 30 min). Surowe odpowiedzi w kolejności `points` — do cech regionalnych
    modelu dobowego (średnia CAMS pozostałych miast treningowych)."""
    key = ("air-forecast-points",
           tuple((round(lat, 2), round(lon, 2)) for lat, lon in points), forecast_days)
    cached = _cache_get(key, FORECAST_TTL_SECONDS)
    if cached is not None:
        return cached  # type: ignore[return-value]

    async with httpx.AsyncClient(timeout=20.0) as client:
        data = await _get_json(
            client,
            AIR_QUALITY_URL,
            {
                "latitude": ",".join(str(lat) for lat, _ in points),
                "longitude": ",".join(str(lon) for _, lon in points),
                "hourly": "pm2_5,pm10,nitrogen_dioxide",
                "forecast_days": forecast_days,
                "timezone": "auto",
            },
        )

    items = data if isinstance(data, list) else [data]
    if len(items) != len(points):
        raise OpenMeteoError("Open-Meteo zwróciło inną liczbę punktów niż zapytano.")
    _cache_set(key, items)
    return items


async def fetch_past_weather(lat: float, lon: float, days: int = 16) -> dict:
    """Godzinowa pogoda z ostatnich ~`days` dób (przez forecast API z past_days, bez luki
    archiwum). Do cech dobowych modelu prognozy (np. długość suchej serii). Kesz 6 h."""
    key = ("past-weather", round(lat, 2), round(lon, 2), days)
    cached = _cache_get(key, TRAINING_TTL_SECONDS)
    if cached is not None:
        return cached  # type: ignore[return-value]

    async with httpx.AsyncClient(timeout=20.0) as client:
        weather = await _get_json(
            client,
            FORECAST_URL,
            {
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m,"
                          "wind_direction_10m,precipitation,cloud_cover,"
                          "boundary_layer_height,shortwave_radiation",
                "past_days": days,
                "forecast_days": 1,
                "timezone": "auto",
            },
        )
    _cache_set(key, weather)
    return weather

