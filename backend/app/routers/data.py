"""Dane historyczne: porównanie lat, korelacje i zestawienia metryk."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from app.dependencies import get_admin_user, get_current_user
from app.models.user import User
from app.services.analytics import correlation_summary, history_summary
from app.services.benchmarks import benchmark_payload
from app.services.forecast_daily import load_daily_bundle
from app.services.gios_training import TrainingSliceError, load_training_slice, slice_meta_public
from app.services.openmeteo import MAX_YEARS, OpenMeteoError, attach_cams_column, fetch_history_frame
from app.services.rate_limit import check_rate_limit, rate_limit

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/data", tags=["Dane historyczne"])


async def _training_frame(
    lat: float,
    lon: float,
    years: int,
    with_cams: bool = False,
    city_hint: str | None = None,
):
    try:
        meta, frame = await run_in_threadpool(load_training_slice, lat, lon, years)
        if with_cams:
            frame = await attach_cams_column(frame, meta["latitude"], meta["longitude"])
        return slice_meta_public(meta), frame
    except TrainingSliceError:
        # Fallback na Azure (brak lokalnego CSV lub miasto poza bazą): wieloletnie archiwum Open-Meteo ERA5 + CAMS
        try:
            frame = await fetch_history_frame(lat, lon, years)
        except OpenMeteoError as exc:
            raise HTTPException(
                status_code=503,
                detail="Nie udało się pobrać wieloletnich danych historycznych z Open-Meteo. Spróbuj za chwilę.",
            ) from exc
        frame = frame.copy()
        frame["latitude"] = lat
        frame["longitude"] = lon
        meta = {
            "pm2_5_source": "archiwum Open-Meteo (CAMS + ERA5)",
            "weather_source": "archiwum ERA5 (Open-Meteo)",
            "dataset_file": "open-meteo",
            "city": (city_hint or "").strip() or f"{lat:.2f}°N, {lon:.2f}°E",
            "latitude": lat,
            "longitude": lon,
            "distance_km": None,
            "years": years,
            "period_start": frame["time"].min().date().isoformat() if len(frame) else None,
            "period_end": frame["time"].max().date().isoformat() if len(frame) else None,
            "n_rows": int(len(frame)),
        }
        return meta, frame


@router.get("/history", summary="Porównanie PM2.5 na przestrzeni lat (GIOŚ / Open-Meteo)")
async def history(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    years: int = Query(3, ge=1, le=MAX_YEARS),
    city: str | None = Query(None, max_length=120),
    current_user: User = Depends(get_admin_user),
):
    check_rate_limit("data_history", str(current_user.id), max_requests=12, window_seconds=60)
    meta, frame = await _training_frame(lat, lon, years, with_cams=False, city_hint=city)
    try:
        result = await run_in_threadpool(history_summary, frame)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["source"] = meta
    return result


@router.get("/correlations", summary="Korelacje PM2.5 z cechami pogodowymi")
async def correlations(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    years: int = Query(3, ge=1, le=MAX_YEARS),
    city: str | None = Query(None, max_length=120),
    current_user: User = Depends(get_admin_user),
):
    check_rate_limit("data_corr", str(current_user.id), max_requests=10, window_seconds=60)
    meta, frame = await _training_frame(lat, lon, years, with_cams=True, city_hint=city)
    try:
        return await run_in_threadpool(correlation_summary, frame, meta)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/benchmarks", summary="Metryki modeli z uczciwych eksperymentów offline")
async def benchmarks(current_user: User = Depends(get_current_user)):
    check_rate_limit("data_benchmarks", str(current_user.id), max_requests=60, window_seconds=60)
    return benchmark_payload()


@router.get(
    "/daily-model",
    summary="Metadane wdrożonego modelu dobowego 1–5 dni",
    dependencies=[Depends(rate_limit("data_daily_meta", max_requests=30, window_seconds=60))],
)
async def daily_model_meta():
    bundle = load_daily_bundle()
    if bundle is None:
        raise HTTPException(status_code=404, detail="Brak pakietu daily_ensemble.joblib na wolumenie.")
    meta = bundle.get("meta", {})
    return {
        "algorithm": "daily_ensemble",
        "feature_set": meta.get("feature_set"),
        "test_2024_accuracy": meta.get("test_2024_accuracy"),
        "test_2024_balanced_accuracy": meta.get("test_2024_balanced_accuracy"),
        "test_2024_f1": meta.get("test_2024_f1"),
        "test_2024_per_h": meta.get("test_2024_per_h"),
        "cities": meta.get("cities"),
        "source": "pakiet produkcyjny daily_ensemble",
    }