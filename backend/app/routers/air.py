"""Live air quality: measured PM2.5 from GIOŚ stations, weather from Open-Meteo."""

import asyncio
import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.air import CurrentAirResponse, ForecastResponse, RegionsResponse
from app.services.air_quality import (
    PM25_GOOD_MAX,
    PM25_MODERATE_MAX,
    classify_pm25,
    level_payload,
)
from app.services.gios import (
    fetch_current_conditions,
    fetch_current_for_points,
    fetch_daily_history,
    fetch_recent_pm25,
)
from app.services.forecast import build_forecast_days, cams_daily_means, weather_frame
from app.services.forecast_daily import load_daily_bundle, nearest_city, predict_daily
from app.services.forecast_hourly import load_hourly_bundle, predict_hourly_nowcast
from app.services.ml import ALGORITHM_LABELS
from app.services.model_store import best_run, latest_runs, load_bundle
from app.services.openmeteo import (
    OpenMeteoError,
    fetch_current,
    fetch_forecast,
    fetch_air_for_points,
    fetch_past_weather,
)
from app.services.rate_limit import rate_limit
from app.services.regions import REGIONS

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/air", tags=["Jakość powietrza"])

_FORECAST_RESP_TTL = 600.0
_FORECAST_RESP_MAX = 256
_forecast_resp_cache: dict[tuple[float, float], tuple[float, dict]] = {}


def _forecast_cache_get(lat: float, lon: float) -> dict | None:
    key = (round(lat, 2), round(lon, 2))
    hit = _forecast_resp_cache.get(key)
    if hit and time.monotonic() - hit[0] < _FORECAST_RESP_TTL:
        return hit[1]
    if hit:
        _forecast_resp_cache.pop(key, None)
    return None


def _forecast_cache_set(lat: float, lon: float, payload: dict) -> None:
    now = time.monotonic()
    if len(_forecast_resp_cache) >= _FORECAST_RESP_MAX:
        expired = [k for k, (ts, _) in _forecast_resp_cache.items() if now - ts >= _FORECAST_RESP_TTL]
        for k in expired:
            _forecast_resp_cache.pop(k, None)
        if len(_forecast_resp_cache) >= _FORECAST_RESP_MAX:
            oldest = sorted(_forecast_resp_cache.items(), key=lambda kv: kv[1][0])[
                : _FORECAST_RESP_MAX // 4
            ]
            for k, _ in oldest:
                _forecast_resp_cache.pop(k, None)
    _forecast_resp_cache[(round(lat, 2), round(lon, 2))] = (now, payload)


async def _gios_or_none(lat: float, lon: float) -> dict | None:
    """Bieżący pomiar GIOŚ; awaria stacji/API nie może wywrócić odpowiedzi."""
    try:
        return await fetch_current_conditions(lat, lon)
    except Exception as exc:
        logger.info("GIOŚ current fallback dla %.3f,%.3f: %s", lat, lon, exc)
        return None


@router.get(
    "/current",
    response_model=CurrentAirResponse,
    summary="Aktualna pogoda i jakość powietrza dla współrzędnych",
    dependencies=[Depends(rate_limit("air_current", max_requests=60, window_seconds=60))],
)
async def get_current_air(
    lat: float = Query(..., ge=-90, le=90, description="Szerokość geograficzna"),
    lon: float = Query(..., ge=-180, le=180, description="Długość geograficzna"),
):
    """Measured PM2.5 from the nearest GIOŚ station when available, CAMS model otherwise."""
    weather_res, measured = await asyncio.gather(
        fetch_current(lat, lon), _gios_or_none(lat, lon), return_exceptions=True
    )
    if isinstance(weather_res, Exception):
        logger.warning("Open-Meteo current data failed: %s", weather_res)
        weather_res = None
    if weather_res is None and measured is None:
        raise HTTPException(
            status_code=502,
            detail="Nie udało się pobrać danych o jakości powietrza. Spróbuj ponownie za chwilę.",
        )

    data = dict(weather_res or {})
    if measured is not None:
        # Pomiar ze stacji zastępuje CAMS dla pyłów i NO2 (bez mieszania CAMS PM10 < GIOŚ PM2.5).
        # Pogoda i europejski indeks AQI pozostają z Open-Meteo.
        data["pm2_5"] = measured["pm2_5"]
        data["pm10"] = measured.get("pm10")
        data["no2"] = measured.get("no2")
        data["time"] = measured["pm2_5_at"]
        source = "GIOŚ"
    else:
        source = "Open-Meteo"

    return {
        **data,
        "station": measured["station"] if measured else None,
        "station_distance_km": measured["distance_km"] if measured else None,
        "level": level_payload(classify_pm25(data.get("pm2_5"))),
        "thresholds": {"good_max": PM25_GOOD_MAX, "moderate_max": PM25_MODERATE_MAX},
        "source": source,
    }


@router.get(
    "/forecast",
    response_model=ForecastResponse,
    summary="Prognoza na kolejne dni: pogoda, ocena modelu i prognoza CAMS",
    dependencies=[Depends(rate_limit("air_forecast", max_requests=40, window_seconds=60))],
)
async def get_forecast(
    lat: float = Query(..., ge=-90, le=90, description="Szerokość geograficzna"),
    lon: float = Query(..., ge=-180, le=180, description="Długość geograficzna"),
    db: Session = Depends(get_db),
):
    """Up to 10 days of weather; the user's best trained model rates each day."""
    cached_resp = _forecast_cache_get(lat, lon)
    if cached_resp is not None:
        return cached_resp

    try:
        raw = await fetch_forecast(lat, lon)
    except OpenMeteoError as exc:
        logger.warning("Open-Meteo forecast failed: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="Nie udało się pobrać prognozy z Open-Meteo. Spróbuj ponownie za chwilę.",
        )

    daily_bundle = load_daily_bundle()
    run = None
    bundle = None
    if daily_bundle is None:
        runs = latest_runs(db)
        run = best_run(runs) if runs else None
        if run is not None:
            try:
                bundle = load_bundle(run)
            except OSError:
                bundle = None  # plik modelu zniknął – pokażemy samą pogodę i CAMS

    # Prognoza na stronie głównej: model dobowy na dni 1–5 (fallback do modelu CSV gdy brak pakietu).
    bundle_for_cards = bundle
    recent = await fetch_recent_pm25(lat, lon) if bundle_for_cards is not None else None

    def compose() -> list[dict]:
        frame = weather_frame(raw["weather"])
        cams = cams_daily_means(raw["air"])
        return build_forecast_days(
            frame,
            cams,
            bundle_for_cards,
            (lat, lon),
            recent["frame"] if recent else None,
        )

    try:
        days = await run_in_threadpool(compose)
    except OpenMeteoError as exc:
        logger.warning("Forecast data unusable: %s", exc)
        raise HTTPException(status_code=502, detail="Prognoza z Open-Meteo jest niepełna.")

    # Model dobowy (specjaliści per horyzont) + nowcast godzinowy (+1 h, +3 h, +6 h).
    daily_used = False
    daily_history_meta: dict | None = None
    short_term: list[dict] = []
    hourly_bundle = load_hourly_bundle()
    per_h_offline = (daily_bundle or {}).get("meta", {}).get("test_2024_per_h") or {}

    if daily_bundle is not None or hourly_bundle is not None:
        city = nearest_city(daily_bundle, lat, lon) if daily_bundle is not None else None
        coros = [
            fetch_daily_history(lat, lon) if daily_bundle is not None else asyncio.sleep(0, result=None),
            fetch_past_weather(lat, lon) if daily_bundle is not None else asyncio.sleep(0, result=None),
            fetch_recent_pm25(lat, lon) if (hourly_bundle is not None and recent is None) else asyncio.sleep(0, result=recent),
        ]
        history, past_raw, hourly_recent = await asyncio.gather(*coros, return_exceptions=True)
        if isinstance(history, Exception) or history is None:
            history = None
        if isinstance(past_raw, Exception):
            past_raw = None
        if isinstance(hourly_recent, Exception):
            hourly_recent = None

        w_frame = weather_frame(raw["weather"])

        if hourly_bundle is not None and hourly_recent is not None:
            try:
                short_term = await run_in_threadpool(
                    predict_hourly_nowcast, hourly_bundle, hourly_recent["frame"], w_frame, lat, lon
                )
            except Exception as exc:
                logger.warning("Hourly nowcast failed: %s", exc)

        # Bez dodatkowych 6× CAMS przy każdej prognozie (limit Open-Meteo) — oth_cams_d z mediany.
        oth_cams = None
        if daily_bundle is not None and history is not None and city is not None:
            try:
                def daily_preds() -> dict:
                    if past_raw is not None:
                        past_frame = weather_frame(past_raw)
                    else:
                        import pandas as pd

                        past_frame = pd.DataFrame()
                    return predict_daily(
                        daily_bundle, city, lat, lon,
                        w_frame, raw["air"], history, past_frame,
                        oth_cams,
                    )

                preds = await run_in_threadpool(daily_preds)
                for day in days:
                    pred = preds.get(day["date"])
                    if pred is not None:
                        day["model"] = pred["model"]
                        h = pred["horizon"]
                        day["horizon"] = h
                        day["uses_history"] = True
                        day["model_source"] = "daily_ensemble"
                        acc = per_h_offline.get(h) or per_h_offline.get(str(h))
                        if acc is not None:
                            day["offline_accuracy"] = float(acc)
                        daily_used = True
                if daily_used and history.attrs.get("station"):
                    daily_history_meta = {
                        "station": history.attrs["station"],
                        "distance_km": history.attrs["distance_km"],
                        "last": history.attrs["last"],
                    }
            except Exception as exc:  # model dobowy jest dodatkiem — prognoza zostaje
                logger.warning("Daily model failed: %s", exc)

    if daily_bundle is not None:
        for idx, day in enumerate(days):
            if day.get("horizon") and day.get("model"):
                continue
            day["model"] = None
            if idx >= 5:
                day["model_note"] = "Klasyfikacja PM2.5 obejmuje pierwszych 5 dni prognozy."
            elif not daily_used:
                day["model_note"] = (
                    "Brak aktualnej historii stacji GIOŚ w promieniu 40 km — "
                    "orientacyjnie dostępna jest prognoza modelu CAMS."
                )

    fallback_used = any(day.get("model") is not None for day in days) and not daily_used
    used = any(day.get("uses_history") for day in days)
    daily_cities = (daily_bundle or {}).get("meta", {}).get("cities") or []
    daily_trained_label = (
        f"{len(daily_cities)} miast GIOŚ (2016–2024)" if daily_cities else "Polska (GIOŚ)"
    )
    payload = {
        "days": days,
        "short_term": short_term,
        "history": (
            daily_history_meta
            if daily_history_meta is not None
            else ({key: recent[key] for key in ("station", "distance_km", "last")} if recent and used else None)
        ),
        "model": (
            {
                "algorithm": "daily_ensemble",
                "algorithm_label": "Zespół dobowy (Adaptive-CAMS + Pogoda/GIOŚ, 1–5 dni)",
                "trained_for": daily_trained_label,
            }
            if daily_used
            else (
                {
                    "algorithm": run.algorithm,
                    "algorithm_label": ALGORITHM_LABELS[run.algorithm],
                    "trained_for": run.city,
                }
                if fallback_used and bundle is not None and run is not None
                else None
            )
        ),
        "source": "Open-Meteo (pogoda), CAMS (stężenia, do ok. 5 dni)",
    }
    _forecast_cache_set(lat, lon, payload)
    return payload


@router.get(
    "/regions",
    response_model=RegionsResponse,
    summary="Aktualne PM2.5 w miastach wojewódzkich (mapa województw)",
    dependencies=[Depends(rate_limit("air_regions", max_requests=30, window_seconds=60))],
)
async def get_regions_air():
    """Measured PM2.5 per voivodeship capital (GIOŚ), CAMS fills the gaps (O3, AQI)."""
    points = [(region["latitude"], region["longitude"]) for region in REGIONS]
    cams_res, measured_res = await asyncio.gather(
        fetch_air_for_points(points),
        fetch_current_for_points(points),
        return_exceptions=True,
    )
    if isinstance(cams_res, Exception):
        logger.warning("Open-Meteo regions data failed: %s", cams_res)
        cams_res = None
    if isinstance(measured_res, Exception):
        logger.warning("GIOŚ regions data failed: %s", measured_res)
        measured_res = None
    if cams_res is None and measured_res is None:
        raise HTTPException(
            status_code=502,
            detail="Nie udało się pobrać danych dla województw. Spróbuj ponownie za chwilę.",
        )

    regions = []
    times = []
    for index, region in enumerate(REGIONS):
        cams = cams_res[index] if cams_res else {}
        measured = measured_res[index] if measured_res else None
        has_measurement = measured is not None and measured.get("pm2_5") is not None
        if has_measurement:
            pm25 = measured["pm2_5"]
            pm10 = measured.get("pm10")
            no2 = measured.get("no2") if measured.get("no2") is not None else cams.get("no2")
            times.append(measured["pm2_5_at"])
        else:
            pm25 = cams.get("pm2_5")
            pm10 = cams.get("pm10")
            no2 = cams.get("no2")
            if cams.get("time"):
                times.append(cams["time"])
        regions.append(
            {
                **region,
                "pm2_5": pm25,
                "pm10": pm10,
                "no2": no2,
                "o3": cams.get("o3"),
                "aqi": cams.get("aqi"),
                "measured": has_measurement,
                "level": level_payload(classify_pm25(pm25)),
            }
        )
    measured_count = sum(1 for r in regions if r["measured"])
    source = (
        f"GIOŚ – pomiary stacyjne ({measured_count}/{len(regions)} miast), "
        "Open-Meteo CAMS: O₃, AQI i uzupełnienia"
        if measured_count
        else "Open-Meteo (model CAMS), odczyt dla miasta wojewódzkiego"
    )
    return {
        "regions": regions,
        "time": max(times) if times else None,
        "thresholds": {"good_max": PM25_GOOD_MAX, "moderate_max": PM25_MODERATE_MAX},
        "source": source,
    }
