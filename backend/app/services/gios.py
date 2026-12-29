"""Ostatnie pomiary PM2.5/PM10/NO2 z najbliższej stacji GIOŚ (publiczne API, bez klucza).

Łączy bieżący endpoint `data/getData` (~3 doby) z archiwalnym `archivalData/getDataBySensor`
(do 21 dób wstecz dla adaptacyjnego debiasingu CAMS w modelu dobowym).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BASE = "https://api.gios.gov.pl/pjp-api/v1/rest"
MAX_DISTANCE_KM = 40.0
CANDIDATES = 15  # sprawdzamy do 15 najbliższych stacji (część nie ma czujnika PM2.5)
STATIONS_TTL = 24 * 3600
DATA_TTL = 15 * 60
MIN_VALUES = 24
WARSAW = ZoneInfo("Europe/Warsaw")

MAX_DATA_CACHE = 512
_stations: dict = {"at": 0.0, "items": []}
_sensors: dict[int, tuple[float, dict[str, list[int]]]] = {}
_data: dict = {}


def _data_cache_set(key, series: pd.Series) -> None:
    now = time.time()
    if len(_data) >= MAX_DATA_CACHE:
        expired = [k for k, (ts, _) in _data.items() if now - ts > DATA_TTL * 4]
        for k in expired:
            _data.pop(k, None)
        if len(_data) >= MAX_DATA_CACHE:
            oldest = sorted(_data.items(), key=lambda kv: kv[1][0])[: MAX_DATA_CACHE // 4]
            for k, _ in oldest:
                _data.pop(k, None)
    _data[key] = (now, series)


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
        if page >= int(body.get("totalPages", 1)) or page >= 20:
            break
    _stations.update(at=time.time(), items=items)
    return items


WANTED = {"PM2.5": "pm2_5", "NO2": "no2", "PM10": "pm10"}


async def _station_sensors(client: httpx.AsyncClient, station_id: int) -> dict[str, list[int]]:
    """Wszystkie identyfikatory stanowisk PM2.5, NO2 i PM10 na stacji (bywają duplikaty/archiwalne)."""
    cached = _sensors.get(station_id)
    if cached and time.time() - cached[0] < STATIONS_TTL:
        return cached[1]
    body = await _get(client, f"station/sensors/{station_id}", size=50)
    found: dict[str, list[int]] = {}
    for row in body.get("Lista stanowisk pomiarowych dla podanej stacji", []):
        code = str(row.get("Wskaźnik - kod", "")).upper()
        if code in WANTED:
            key = WANTED[code]
            try:
                sid = int(row["Identyfikator stanowiska"])
            except (KeyError, TypeError, ValueError):
                continue
            found.setdefault(key, [])
            if sid not in found[key]:
                found[key].append(sid)
    if len(_sensors) >= MAX_DATA_CACHE:
        oldest = sorted(_sensors.items(), key=lambda kv: kv[1][0])[: MAX_DATA_CACHE // 4]
        for k, _ in oldest:
            _sensors.pop(k, None)
    _sensors[station_id] = (time.time(), found)
    return found


def _rows_to_series(rows: list[dict]) -> pd.Series:
    times, values = [], []
    for row in rows:
        if row.get("Wartość") is None:
            continue
        times.append(row["Data"])
        values.append(float(row["Wartość"]))
    if not times:
        return pd.Series(dtype=float)
    index = pd.to_datetime(times)
    # GIOŚ podaje czas w stałym UTC+1; przeliczamy na czas lokalny jak w prognozie Open-Meteo
    index = index.tz_localize("Etc/GMT-1").tz_convert(WARSAW).tz_localize(None)
    series = pd.Series(values, index=index).sort_index()
    return series[~series.index.duplicated(keep="last")]


async def _recent_series(client: httpx.AsyncClient, sensor_id: int) -> pd.Series:
    cached = _data.get(sensor_id)
    if cached and time.time() - cached[0] < DATA_TTL:
        return cached[1]
    try:
        body = await _get(client, f"data/getData/{sensor_id}", size=100)
        series = _rows_to_series(body.get("Lista danych pomiarowych", []))
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (400, 404):
            # Nieaktywne/archiwalne stanowisko na stacji - pamiętaj pusty wynik, żeby nie odpytywać co sekundę.
            series = pd.Series(dtype=float)
            _data_cache_set(sensor_id, series)
            return series
        raise
    _data_cache_set(sensor_id, series)
    return series


async def _first_recent(
    client: httpx.AsyncClient, sensor_ids: list[int], min_len: int = 1
) -> tuple[int, pd.Series] | None:
    """Zwraca (sensor_id, seria) dla pierwszego działającego stanowiska danego wskaźnika."""
    for sid in sensor_ids:
        try:
            series = await _recent_series(client, sid)
        except httpx.HTTPError:
            continue
        if len(series) >= min_len:
            return sid, series
    return None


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
                    pm_hit = await _first_recent(client, sensors["pm2_5"], min_len=MIN_VALUES)
                    if pm_hit is None:
                        continue
                    _, series = pm_hit
                    extra = {}
                    for name in ("no2", "pm10"):
                        if name in sensors:
                            hit = await _first_recent(client, sensors[name], min_len=1)
                            if hit is not None:
                                extra[name] = hit[1]
                except httpx.HTTPError as exc:
                    logger.info("GIOŚ: pomijam stację %s: %s", station["name"], exc)
                    continue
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


async def _long_series(
    client: httpx.AsyncClient, sensor_id: int, days: int, recent_hint: pd.Series | None = None
) -> pd.Series:
    """Seria godzinowa do `days` wstecz (1 strona archivalData 20d + bieżące ~3d z data/getData)."""
    key = ("long", sensor_id, days)
    cached = _data.get(key)
    if cached and time.time() - cached[0] < DATA_TTL * 4:
        return cached[1]

    parts: list[pd.Series] = []
    # 1. Ostatnie ~3 doby na żywo (szybkie i zcache'owane); archiwum dociąga tylko starsze 20 dób (<= 480 godz. = 1 zapytanie!).
    recent = recent_hint
    if recent is None:
        try:
            recent = await _recent_series(client, sensor_id)
        except httpx.HTTPError:
            recent = pd.Series(dtype=float)
    if not recent.empty:
        parts.append(recent)

    try:
        now_utc1 = datetime.now(ZoneInfo("Etc/GMT-1"))
        arch_end = now_utc1 - timedelta(days=2) if not recent.empty else now_utc1
        arch_start = now_utc1 - timedelta(days=min(days + 1, 22))
        body = await _get(
            client,
            f"archivalData/getDataBySensor/{sensor_id}",
            dateFrom=arch_start.strftime("%Y-%m-%d %H:%M"),
            dateTo=arch_end.strftime("%Y-%m-%d %H:%M"),
            size=500,
            page=0,
        )
        rows = body.get("Lista archiwalnych wyników pomiarów", [])
        if rows:
            parts.append(_rows_to_series(rows))
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.info("GIOŚ archival fallback dla czujnika %s: %s", sensor_id, exc)

    if not parts:
        series = pd.Series(dtype=float)
    else:
        series = pd.concat(parts).sort_index()
        series = series[~series.index.duplicated(keep="last")]
    _data_cache_set(key, series)
    return series


async def fetch_daily_history(lat: float, lon: float, days: int = 21) -> pd.DataFrame | None:
    """Dobowe średnie pomiarów (PM2.5, NO2, PM10) z ostatnich ~`days` dób z najbliższej
    stacji GIOŚ - historia dla dobowego modelu prognozy. Indeks: data (czas warszawski)."""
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
                    # Najpierw znajdujemy aktywne stanowisko PM2.5 po szybkim data/getData
                    pm_hit = await _first_recent(client, sensors["pm2_5"], min_len=1)
                    if pm_hit is None:
                        continue
                    active_hits: dict[str, tuple[int, pd.Series]] = {"pm2_5": pm_hit}
                    for name in ("no2", "pm10"):
                        if name in sensors:
                            hit = await _first_recent(client, sensors[name], min_len=1)
                            if hit is not None:
                                active_hits[name] = hit

                    # Archiwum 20d dla PM2.5, NO2 i PM10 pobieramy równolegle (1 strona każdy)
                    names = list(active_hits.keys())
                    fetched = await asyncio.gather(
                        *(
                            _long_series(client, active_hits[n][0], days, active_hits[n][1])
                            for n in names
                        ),
                        return_exceptions=True,
                    )
                    series_map = {
                        n: s
                        for n, s in zip(names, fetched)
                        if not isinstance(s, Exception) and not s.empty
                    }
                    if "pm2_5" not in series_map:
                        continue
                    pm_series = series_map["pm2_5"]
                    frame = pd.DataFrame(series_map)
                except httpx.HTTPError as exc:
                    logger.info("GIOŚ: pomijam stację %s: %s", station["name"], exc)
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
                out = daily.dropna(how="all")
                if out["pm2_5"].dropna().empty:
                    continue
                out.attrs["station"] = station["name"]
                out.attrs["distance_km"] = round(distance, 1)
                out.attrs["last"] = pm_series.index.max().strftime("%Y-%m-%d %H:%M")
                return out
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.warning("GIOŚ: nie udało się pobrać historii dobowej: %s", exc)
    return None


# Starszy odczyt traktujemy jak brak danych - wtedy zostaje model CAMS jako fallback.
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
        if now - at > pd.Timedelta(hours=MAX_MEASUREMENT_AGE_HOURS):
            if name == "pm2_5":
                return None
            continue  # nie mieszaj przestarzałych odczytów NO2/PM10 z aktualną godziną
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
