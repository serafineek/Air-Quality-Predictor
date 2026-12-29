"""Daily forecast: Open-Meteo hourly weather -> per-day summary + model + CAMS."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.air_quality import CLASS_KEYS, CLASS_LABELS, classify_pm25, level_payload
from app.services.features import (
    BASE_FEATURES,
    FEATURES,
    HISTORY_FEATURES,
    build_features,
    fill_missing,
    history_tables,
)
from app.services.ml import class_probabilities
from app.services.openmeteo import FORECAST_PAST_DAYS, OpenMeteoError

MIN_HOURS_PER_DAY = 12
MIN_CAMS_HOURS = 18


def _num(value) -> float | None:
    """Plain float or None (NaN is not valid JSON)."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(number) else round(number, 2)


def weather_frame(weather: dict) -> pd.DataFrame:
    hourly = weather.get("hourly") or {}
    if not hourly.get("time"):
        raise OpenMeteoError("Open-Meteo nie zwróciło prognozy godzinowej.")

    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(hourly["time"]),
            "temperature": hourly.get("temperature_2m"),
            "humidity": hourly.get("relative_humidity_2m"),
            "pressure": hourly.get("surface_pressure"),
            "wind_speed": hourly.get("wind_speed_10m"),
            "weather_code": hourly.get("weather_code"),
            "precipitation": hourly.get("precipitation"),
            "wind_direction": hourly.get("wind_direction_10m"),
            "cloud_cover": hourly.get("cloud_cover"),
            "boundary_layer_height": hourly.get("boundary_layer_height"),
            "shortwave_radiation": hourly.get("shortwave_radiation"),
        }
    )
    for column in [
        *BASE_FEATURES,
        "weather_code",
        "precipitation",
        "wind_direction",
        "cloud_cover",
        "boundary_layer_height",
        "shortwave_radiation",
    ]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["date"] = frame["time"].dt.strftime("%Y-%m-%d")
    return frame


def cams_daily_means(air: dict | None) -> dict[str, float]:
    """Daily mean PM2.5 from the CAMS forecast (days with too few hours are skipped)."""
    hourly = (air or {}).get("hourly") or {}
    if not hourly.get("time") or not hourly.get("pm2_5"):
        return {}

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(hourly["time"]).strftime("%Y-%m-%d"),
            "pm2_5": pd.to_numeric(pd.Series(hourly["pm2_5"]), errors="coerce"),
        }
    )
    means = {}
    for date, group in frame.groupby("date"):
        valid = group["pm2_5"].dropna()
        if len(valid) >= MIN_CAMS_HOURS:
            means[str(date)] = float(valid.mean())
    return means


MAX_HISTORY_AGE_HOURS = 36  # starsze pomiary uznajemy za nieaktualne


def attach_history(frame: pd.DataFrame, history: pd.DataFrame | pd.Series | None) -> set[str]:
    """Dodaje do prognozy cechy z pomiarów: dziś znamy wczorajsze stężenia, jutro sprzed 2 dób.

    Dla dalszych dni model dostaje brak historii (wiek 0). Zwraca daty, które z niej korzystają.
    """
    frame["history_age"] = 0.0
    for name in HISTORY_FEATURES[1:]:
        frame[name] = np.nan
    if history is None or history.empty:
        return set()
    if isinstance(history, pd.Series):
        history = history.to_frame("pm2_5")
    last = history["pm2_5"].dropna().index.max()
    if pd.isna(last):
        return set()
    now = pd.Timestamp.now(tz="Europe/Warsaw").tz_localize(None)
    if now - last > pd.Timedelta(hours=MAX_HISTORY_AGE_HOURS):
        return set()

    index = pd.date_range(history.index.min().floor("h"), max(frame["time"].max(), last), freq="h")
    tables = history_tables(history.reindex(index))
    today = now.normalize()
    days_ahead = ((frame["time"].dt.normalize() - today) / pd.Timedelta(days=1)).round().astype(int)
    used: set[str] = set()
    for age in (1, 2):
        rows = days_ahead.eq(age - 1).to_numpy()
        if not rows.any():
            continue
        values = tables[age].reindex(frame.loc[rows, "time"])
        ok = values["pm_mean_24"].notna().to_numpy()
        target = frame.index[rows][ok]
        frame.loc[target, "history_age"] = float(age)
        for name in HISTORY_FEATURES[1:]:
            frame.loc[target, name] = values[name].to_numpy()[ok]
        used.update(frame.loc[target, "date"].unique())
    return used


def build_forecast_days(
    frame: pd.DataFrame,
    cams: dict[str, float],
    bundle: dict | None = None,
    location: tuple[float, float] | None = None,
    history: pd.Series | None = None,
) -> list[dict]:
    """Summarise each day. With a model bundle, predict every hour and average the probabilities,
    which matches how the model was trained (hourly rows) better than using daily means.
    Past days (requested only to compute 24 h averages) are not shown."""
    frame = frame.sort_values("time").reset_index(drop=True)
    if location is not None:
        frame["latitude"], frame["longitude"] = location
    history_dates = attach_history(frame, history) if bundle is not None else set()
    first_shown = frame["time"].min().normalize() + pd.Timedelta(days=FORECAST_PAST_DAYS)

    probs_by_hour = None
    if bundle is not None:
        features = bundle.get("features") or FEATURES
        built = build_features(frame)
        built = fill_missing(built, bundle["medians"])[features]
        probs_by_hour = pd.DataFrame(class_probabilities(bundle["model"], built))
        probs_by_hour["date"] = frame["date"].to_numpy()
        probs_by_hour["ok"] = frame[BASE_FEATURES].notna().all(axis=1).to_numpy()

    days = []
    for date, group in frame.groupby("date", sort=True):
        if pd.Timestamp(str(date)) < first_shown:
            continue
        complete = group.dropna(subset=BASE_FEATURES)
        if len(complete) < MIN_HOURS_PER_DAY:
            continue

        codes = group["weather_code"].dropna().astype(int)
        cams_value = cams.get(str(date))
        day = {
            "date": str(date),
            "temp_min": _num(complete["temperature"].min()),
            "temp_max": _num(complete["temperature"].max()),
            "temperature": _num(complete["temperature"].mean()),
            "humidity": _num(complete["humidity"].mean()),
            "wind_speed": _num(complete["wind_speed"].mean()),
            "pressure": _num(complete["pressure"].mean()),
            "precipitation": _num(group["precipitation"].fillna(0).sum()),
            "weather_code": int(codes.mode().iloc[0]) if len(codes) else None,
            "cams_pm2_5": _num(cams_value),
            "cams_level": level_payload(classify_pm25(cams_value)),
            "model": None,
            "uses_history": str(date) in history_dates,
        }

        if probs_by_hour is not None:
            rows = probs_by_hour[(probs_by_hour["date"] == date) & probs_by_hour["ok"]]
            probabilities = rows[list(range(len(CLASS_LABELS)))].to_numpy().mean(axis=0)
            index = int(np.argmax(probabilities))
            day["model"] = {
                "predicted_class": CLASS_LABELS[index],
                "predicted_key": CLASS_KEYS[index],
                "probabilities": {
                    CLASS_LABELS[i]: float(probabilities[i]) for i in range(len(CLASS_LABELS))
                },
            }
        days.append(day)
    return days
