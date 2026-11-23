"""Ostatnie pomiary PM2.5 z najbliższej stacji GIOŚ (publiczne API, bez klucza).

API zwraca godzinowe wyniki z około 3 ostatnich dób. Używamy ich jako "wczorajszych
stężeń" dla modelu: to ta sama wielkość, na której model się uczył (pomiary ze stacji).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BASE = "https://api.gios.gov.pl/pjp-api/v1/rest"
MAX_DISTANCE_KM = 40.0
CANDIDATES = 6  # tyle najbliższych stacji sprawdzamy w poszukiwaniu czujnika PM2.5
STATIONS_TTL = 24 * 3600
DATA_TTL = 15 * 60
MIN_VALUES = 24
WARSAW = ZoneInfo("Europe/Warsaw")

_stations: dict = {"at": 0.0, "items": []}
_sensors: dict[int, dict[str, int]] = {}
_data: dict = {}


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p = math.pi / 180
    a = (
        0.5
        - math.cos((lat2 - lat1) * p) / 2
        + math.cos(lat1 * p) * math.cos(lat2 * p) * (1 - math.cos((lon2 - lon1) * p)) / 2
    )
    return 12742 * math.asin(math.sqrt(a))


async def _get(client: httpx.AsyncClient, path: str, **params) -> dict:
    response = await client.get(f"{BASE}/{path}", params=params)
    response.raise_for_status()
    return response.json()


async def _load_stations(client: httpx.AsyncClient) -> list[dict]:
    if _stations["items"] and time.time() - _stations["at"] < STATIONS_TTL:
        return _stations["items"]
    items, page = [], 0
    while True:
        body = await _get(client, "station/findAll", size=500, page=page)
        for row in body.get("Lista stacji pomiarowych", []):
            try:
                items.append(
                    {
                        "id": int(row["Identyfikator stacji"]),
                        "name": row.get("Nazwa stacji") or row.get("Kod stacji"),
                        "lat": float(row["WGS84 φ N"]),
                        "lon": float(row["WGS84 λ E"]),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
        page += 1
        if page >= int(body.get("totalPages", 1)):
            break
    _stations.update(at=time.time(), items=items)
    return items


WANTED = {"PM2.5": "pm2_5", "NO2": "no2", "PM10": "pm10"}


async def _station_sensors(client: httpx.AsyncClient, station_id: int) -> dict[str, int]:
    """Identyfikatory czujników PM2.5, NO2 i PM10 danej stacji (te, które ma)."""
    if station_id in _sensors:
        return _sensors[station_id]
    body = await _get(client, f"station/sensors/{station_id}", size=50)
    found: dict[str, int] = {}
    for row in body.get("Lista stanowisk pomiarowych dla podanej stacji", []):
        code = str(row.get("Wskaźnik - kod", "")).upper()
        if code in WANTED and WANTED[code] not in found:
            found[WANTED[code]] = int(row["Identyfikator stanowiska"])
    _sensors[station_id] = found
    return found


async def _recent_series(client: httpx.AsyncClient, sensor_id: int) -> pd.Series:
    cached = _data.get(sensor_id)
    if cached and time.time() - cached[0] < DATA_TTL:
        return cached[1]
    body = await _get(client, f"data/getData/{sensor_id}", size=100)
    rows = body.get("Lista danych pomiarowych", [])
    times, values = [], []
    for row in rows:
        if row.get("Wartość") is None:
            continue
        times.append(row["Data"])
        values.append(float(row["Wartość"]))
    if not times:
        series = pd.Series(dtype=float)
    else:
        index = pd.to_datetime(times)
        # GIOŚ podaje czas w stałym UTC+1; przeliczamy na czas lokalny jak w prognozie Open-Meteo
        index = index.tz_localize("Etc/GMT-1").tz_convert(WARSAW).tz_localize(None)
        series = pd.Series(values, index=index).sort_index()
        series = series[~series.index.duplicated()]
    _data[sensor_id] = (time.time(), series)
    return series


async def fetch_recent_pm25(lat: float, lon: float) -> dict | None:
    """Ostatnie godzinowe PM2.5 z najbliższej stacji lub None, gdy nic sensownego nie ma."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            stations = await _load_stations(client)
            ranked = sorted(
                ((_distance_km(lat, lon, s["lat"], s["lon"]), s) for s in stations), key=lambda x: x[0]
            )
            for distance, station in ranked[:CANDIDATES]:
                if distance > MAX_DISTANCE_KM:
                    break
                try:
                    sensors = await _station_sensors(client, station["id"])
                    if "pm2_5" not in sensors:
                        continue
                    series = await _recent_series(client, sensors["pm2_5"])
                    extra = {}
                    for name in ("no2", "pm10"):  # dodatkowe zanieczyszczenia, jeśli stacja je mierzy
                        if name in sensors:
                            try:
                                extra[name] = await _recent_series(client, sensors[name])
                            except httpx.HTTPError:
                                continue
                except httpx.HTTPError as exc:  # jedna stacja bez danych nie przerywa szukania
                    logger.info("GIOŚ: pomijam stację %s: %s", station["name"], exc)
                    continue
                if len(series) >= MIN_VALUES:
                    frame = pd.DataFrame({"pm2_5": series, **extra}).sort_index()
                    return {
                        "series": series,
                        "frame": frame,
                        "station": station["name"],
                        "distance_km": round(distance, 1),
                        "last": series.index.max().strftime("%Y-%m-%d %H:%M"),
                    }
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.warning("GIOŚ: nie udało się pobrać pomiarów: %s", exc)
    return None


async def _long_series(client: httpx.AsyncClient, sensor_id: int, hours: int) -> pd.Series:
    """Dłuższa seria godzinowa (do `hours` wstecz) — dla cech dobowych modelu prognozy."""
    key = ("long", sensor_id, hours)
    cached = _data.get(key)
    if cached and time.time() - cached[0] < DATA_TTL * 4:
        return cached[1]
    body = await _get(client, f"data/getData/{sensor_id}", size=hours + 24)
    rows = body.get("Lista danych pomiarowych", [])
    times, values = [], []
    for row in rows:
        if row.get("Wartość") is None:
            continue
        times.append(row["Data"])
        values.append(float(row["Wartość"]))
    if not times:
        series = pd.Series(dtype=float)
    else:
        index = pd.to_datetime(times)
        index = index.tz_localize("Etc/GMT-1").tz_convert(WARSAW).tz_localize(None)
        series = pd.Series(values, index=index).sort_index()
        series = series[~series.index.duplicated()]
    _data[key] = (time.time(), series)
    return series


async def fetch_daily_history(lat: float, lon: float, days: int = 21) -> pd.DataFrame | None:
    """Dobowe średnie pomiarów (PM2.5, NO2, PM10) z ostatnich ~`days` dób z najbliższej
    stacji GIOŚ — historia dla dobowego modelu prognozy. Indeks: data (czas warszawski)."""
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            stations = await _load_stations(client)
            ranked = sorted(
                ((_distance_km(lat, lon, s["lat"], s["lon"]), s) for s in stations), key=lambda x: x[0]
            )
            for distance, station in ranked[:CANDIDATES]:
                if distance > MAX_DISTANCE_KM:
                    break
                try:
                    sensors = await _station_sensors(client, station["id"])
                    if "pm2_5" not in sensors:
                        continue
                    hours = days * 24
                    frame = pd.DataFrame({"pm2_5": await _long_series(client, sensors["pm2_5"], hours)})
                    for name in ("no2", "pm10"):
                        if name in sensors:
                            try:
                                frame[name] = await _long_series(client, sensors[name], hours)
                            except httpx.HTTPError:
                                continue
                except httpx.HTTPError as exc:
                    logger.info("GIOŚ: pomijam stację %s: %s", station["name"], exc)
                    continue
                if frame["pm2_5"].dropna().empty:
                    continue
                daily = frame.resample("D").mean()
                counts = frame["pm2_5"].resample("D").count()
                daily.loc[counts < 8, "pm2_5"] = np.nan  # zbyt uboga doba = brak
                hrs = frame.index.hour
                night = hrs.isin({22, 23, 0, 1, 2, 3, 4, 5})
                morning = hrs.isin({6, 7, 8, 9})
                evening = hrs.isin({18, 19, 20, 21, 22, 23})
                daily["pm_night"] = frame["pm2_5"][night].resample("D").mean()
                daily["pm_morning"] = frame["pm2_5"][morning].resample("D").mean()
                daily["pm_eve"] = frame["pm2_5"][evening].resample("D").mean()
                daily["pm_max_hour"] = frame["pm2_5"].resample("D").max()
                if "no2" in frame.columns:
                    daily["no2_eve"] = frame.loc[evening, "no2"].resample("D").mean()
                    daily["no2_morning"] = frame.loc[morning, "no2"].resample("D").mean()
                if "pm10" in frame.columns:
                    daily["pm10_eve"] = frame.loc[evening, "pm10"].resample("D").mean()
                return daily.dropna(how="all")
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.warning("GIOŚ: nie udało się pobrać historii dobowej: %s", exc)
    return None


# Starszy odczyt traktujemy jak brak danych – wtedy zostaje model CAMS jako fallback.
MAX_MEASUREMENT_AGE_HOURS = 6


async def fetch_current_conditions(lat: float, lon: float) -> dict | None:
    """Najświeższy zmierzony odczyt (nie model) z najbliższej stacji GIOŚ.

    Zwraca ostatnie niepuste godzinowe wartości PM2.5/NO2/PM10 wraz z czasem pomiaru,
    stacją i odległością albo None, gdy w pobliżu nie ma stacji albo odczyt PM2.5
    jest starszy niż MAX_MEASUREMENT_AGE_HOURS.
    """
    recent = await fetch_recent_pm25(lat, lon)
    if not recent:
        return None
    frame = recent["frame"]
    now = pd.Timestamp.now(tz=WARSAW).tz_localize(None)
    out: dict = {"station": recent["station"], "distance_km": recent["distance_km"]}
    for name in ("pm2_5", "no2", "pm10"):
        if name not in frame:
            continue
        series = frame[name].dropna()
        if series.empty:
            continue
        at = series.index[-1]
        if name == "pm2_5" and now - at > pd.Timedelta(hours=MAX_MEASUREMENT_AGE_HOURS):
            return None
        out[name] = round(float(series.iloc[-1]), 1)
        out[f"{name}_at"] = at.strftime("%Y-%m-%dT%H:%M")
    return out if "pm2_5" in out else None


async def fetch_current_for_points(
    points: list[tuple[float, float]], concurrency: int = 4
) -> list[dict | None]:
    """Bieżące pomiary GIOŚ dla wielu punktów naraz (mapa województw).

    Kolejność wyników odpowiada kolejności punktów; None tam, gdzie brak pomiaru.
    Limit współbieżności chroni publiczne API GIOŚ przed zalaniem zapytaniami.
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def one(lat: float, lon: float) -> dict | None:
        async with semaphore:
            try:
                return await fetch_current_conditions(lat, lon)
            except Exception as exc:  # jedno miasto nie może wywrócić całej mapy
                logger.info("GIOŚ: brak bieżącego pomiaru dla %.3f,%.3f: %s", lat, lon, exc)
                return None

    return list(await asyncio.gather(*(one(lat, lon) for lat, lon in points)))
