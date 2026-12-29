"""Short-term hourly PM2.5 nowcast (+1 h, +3 h, +6 h) using live GIOŚ + Open-Meteo forecast."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from scipy.special import erf

from app.config import settings
from app.services.air_quality import CLASS_KEYS, CLASS_LABELS

logger = logging.getLogger(__name__)

HOURLY_BUNDLE_NAME = "hourly_nowcast.joblib"
HOURLY_BUNDLE_PATH = Path(settings.MODELS_DIR) / HOURLY_BUNDLE_NAME
HOURLY_BUNDLED_FALLBACK = Path(settings.BUNDLED_MODELS_DIR) / HOURLY_BUNDLE_NAME
LOG15 = math.log1p(15.0)
LOG35 = math.log1p(35.0)
WARSAW = ZoneInfo("Europe/Warsaw")
MAX_STALE_HOURS = 6

_cache: tuple[str, float, dict] | None = None
CACHE_TTL = 3600.0


def load_hourly_bundle() -> dict | None:
    """Load hourly nowcast bundle from disk (mtime-cached; falls back to /app/bundled_models)."""
    global _cache
    path = HOURLY_BUNDLE_PATH if HOURLY_BUNDLE_PATH.is_file() else HOURLY_BUNDLED_FALLBACK
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    key = str(path)
    if _cache and _cache[0] == key and _cache[1] == mtime:
        return _cache[2]
    try:
        bundle = joblib.load(path)
    except OSError:
        return None
    _cache = (key, mtime, bundle)
    return bundle


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))


def _reg_to_proba(mu_log: np.ndarray, sigma_log: float) -> np.ndarray:
    p_le15 = _norm_cdf((LOG15 - mu_log) / sigma_log)
    p_le35 = _norm_cdf((LOG35 - mu_log) / sigma_log)
    out = np.clip(
        np.column_stack([
            np.clip(p_le15, 0.0, 1.0),
            np.clip(p_le35 - p_le15, 0.0, 1.0),
            np.clip(1.0 - p_le35, 0.0, 1.0),
        ]),
        1e-6,
        1.0,
    )
    return out / out.sum(axis=1, keepdims=True)


def _predict_models(models: list[dict], X: pd.DataFrame) -> np.ndarray:
    base_log = np.log1p(np.clip(X["pm_t0"].to_numpy(dtype=np.float64), 0.0, None))
    ps = []
    for entry in models:
        if entry["kind"] == "clf":
            ps.append(entry["model"].predict_proba(X))
        elif entry["kind"] == "resid_reg":
            mu_log = base_log + entry["model"].predict(X)
            ps.append(_reg_to_proba(mu_log, float(entry["sigma"])))
    p = np.mean(ps, axis=0)
    p = np.clip(p, 1e-6, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def predict_hourly_nowcast(
    bundle: dict,
    gios_frame: pd.DataFrame,
    weather_hourly: pd.DataFrame,
    lat: float,
    lon: float,
) -> list[dict]:
    """Predict PM2.5 quality class for +1 h, +3 h, +6 h ahead from latest GIOŚ reading."""
    if gios_frame is None or gios_frame.empty or weather_hourly is None or weather_hourly.empty:
        return []
    if "pm2_5" not in gios_frame.columns:
        return []

    gf = gios_frame.sort_index()
    gf = gf[~gf.index.duplicated(keep="last")]
    pm_valid = gf["pm2_5"].dropna()
    if pm_valid.empty:
        return []

    t0 = pd.Timestamp(pm_valid.index[-1])
    now_local = pd.Timestamp.now(tz=WARSAW).tz_localize(None)
    if (now_local - t0).total_seconds() > MAX_STALE_HOURS * 3600:
        return []

    # Reindex station history onto continuous hourly grid up to t0
    grid_start = t0 - pd.Timedelta(hours=72)
    hgrid = pd.date_range(grid_start, t0, freq="h")
    gf = gf.reindex(hgrid)
    pm = gf["pm2_5"]
    no2 = gf["no2"] if "no2" in gf.columns else pd.Series(np.nan, index=hgrid)
    pm10 = gf["pm10"] if "pm10" in gf.columns else pd.Series(np.nan, index=hgrid)

    def _at(series: pd.Series, ts: pd.Timestamp) -> float:
        v = series.get(ts, np.nan)
        return float(v) if pd.notna(v) else np.nan

    pm_t0 = _at(pm, t0)
    if pd.isna(pm_t0):
        return []

    # Continuous hourly weather indexed by time
    wf = weather_hourly.copy()
    wf["time"] = pd.to_datetime(wf["time"])
    wf = wf.drop_duplicates("time").sort_values("time").set_index("time")

    def _w(col: str, ts: pd.Timestamp) -> float:
        if col not in wf.columns or ts not in wf.index:
            return np.nan
        v = wf.loc[ts, col]
        return float(v) if pd.notna(v) else np.nan

    # Shared station history at t0
    pm_ewm3 = float(pm.ewm(halflife=3, min_periods=1).mean().iloc[-1])
    pm_ewm6 = float(pm.ewm(halflife=6, min_periods=1).mean().iloc[-1])
    pm_tail6 = pm.tail(6)
    pm_tail12 = pm.tail(12)
    pm_tail24 = pm.tail(24)
    pm_mean6 = float(pm_tail6.mean()) if pm_tail6.notna().sum() >= 2 else np.nan
    pm_mean12 = float(pm_tail12.mean()) if pm_tail12.notna().sum() >= 4 else np.nan
    pm_mean24 = float(pm_tail24.mean()) if pm_tail24.notna().sum() >= 6 else np.nan
    pm_std6 = float(pm_tail6.std()) if pm_tail6.notna().sum() >= 2 else np.nan
    pm_std24 = float(pm_tail24.std()) if pm_tail24.notna().sum() >= 6 else np.nan
    pm_max24 = float(pm_tail24.max()) if pm_tail24.notna().sum() >= 6 else np.nan
    pm_min24 = float(pm_tail24.min()) if pm_tail24.notna().sum() >= 6 else np.nan

    no2_t0 = _at(no2, t0)
    pm10_t0 = _at(pm10, t0)
    no2_mean6 = float(no2.tail(6).mean()) if no2.tail(6).notna().sum() >= 2 else np.nan
    pm10_mean6 = float(pm10.tail(6).mean()) if pm10.tail(6).notna().sum() >= 2 else np.nan

    hr1 = pd.Timedelta(hours=1)
    base_hist = {
        "pm_t0": pm_t0,
        "pm_m1": _at(pm, t0 - 1 * hr1),
        "pm_m2": _at(pm, t0 - 2 * hr1),
        "pm_m3": _at(pm, t0 - 3 * hr1),
        "pm_m6": _at(pm, t0 - 6 * hr1),
        "pm_m12": _at(pm, t0 - 12 * hr1),
        "pm_m24": _at(pm, t0 - 24 * hr1),
        "pm_m48": _at(pm, t0 - 48 * hr1),
        "pm_ewm3": pm_ewm3,
        "pm_ewm6": pm_ewm6,
        "pm_mean6": pm_mean6,
        "pm_mean12": pm_mean12,
        "pm_mean24": pm_mean24,
        "pm_std6": pm_std6,
        "pm_std24": pm_std24,
        "pm_max24": pm_max24,
        "pm_min24": pm_min24,
        "log_pm_t0": math.log1p(max(pm_t0, 0.0)),
        "log_pm_mean6": math.log1p(max(pm_mean6, 0.0)) if pd.notna(pm_mean6) else np.nan,
        "log_pm_mean24": math.log1p(max(pm_mean24, 0.0)) if pd.notna(pm_mean24) else np.nan,
        "no2_t0": no2_t0,
        "no2_diff_3h": no2_t0 - _at(no2, t0 - 3 * hr1),
        "no2_mean6": no2_mean6,
        "pm10_t0": pm10_t0,
        "pm10_diff_3h": pm10_t0 - _at(pm10, t0 - 3 * hr1),
        "pm10_mean6": pm10_mean6,
        "pm_pm10_ratio": (
            min(max(pm_t0 / max(pm10_t0, 1.0), 0.0), 2.0) if pd.notna(pm10_t0) else np.nan
        ),
    }
    base_hist["pm_diff_1h"] = pm_t0 - base_hist["pm_m1"]
    base_hist["pm_diff_3h"] = pm_t0 - base_hist["pm_m3"]
    base_hist["pm_diff_6h"] = pm_t0 - base_hist["pm_m6"]
    base_hist["pm_diff_24h"] = pm_t0 - base_hist["pm_m24"]

    features = bundle["features"]
    metrics_2024 = (bundle.get("meta") or {}).get("metrics_2024") or {}
    out = []

    for h in bundle.get("horizons", (1, 3, 6)):
        h_int = int(h)
        models = bundle["models"].get(h_int) or bundle["models"].get(str(h_int))
        if not models:
            continue
        target_t = t0 + pd.Timedelta(hours=h_int)
        if target_t <= now_local or target_t not in wf.index:
            continue

        row = dict(base_hist)
        row["pm_same_hr_yest"] = _at(pm, target_t - pd.Timedelta(hours=24))
        row["pm_same_hr_2d"] = _at(pm, target_t - pd.Timedelta(hours=48))

        for col in (
            "temperature", "humidity", "wind_speed", "pressure",
            "precipitation", "cloud_cover", "boundary_layer_height", "shortwave_radiation",
        ):
            row[col] = _w(col, target_t)

        wd = _w("wind_direction", target_t)
        if pd.notna(wd):
            rad = math.radians(wd)
            row["wind_dir_sin"], row["wind_dir_cos"] = math.sin(rad), math.cos(rad)
        else:
            row["wind_dir_sin"], row["wind_dir_cos"] = np.nan, np.nan

        row["temp_delta"] = row["temperature"] - _w("temperature", t0)
        row["wind_delta"] = row["wind_speed"] - _w("wind_speed", t0)
        row["blh_delta"] = row["boundary_layer_height"] - _w("boundary_layer_height", t0)
        row["hum_delta"] = row["humidity"] - _w("humidity", t0)
        row["pres_delta"] = row["pressure"] - _w("pressure", t0)

        path_slice = wf.loc[t0 + hr1 : target_t]
        row["rain_path"] = (
            float(path_slice["precipitation"].sum())
            if "precipitation" in path_slice.columns and not path_slice.empty
            else np.nan
        )
        row["wind_path_mean"] = (
            float(path_slice["wind_speed"].mean())
            if "wind_speed" in path_slice.columns and not path_slice.empty
            else np.nan
        )
        row["blh_path_min"] = (
            float(path_slice["boundary_layer_height"].min())
            if "boundary_layer_height" in path_slice.columns and not path_slice.empty
            else np.nan
        )

        w24 = wf.loc[target_t - pd.Timedelta(hours=23) : target_t]
        row["wind_mean_24h"] = (
            float(w24["wind_speed"].mean()) if "wind_speed" in w24.columns and len(w24) >= 6 else np.nan
        )
        row["temp_mean_24h"] = (
            float(w24["temperature"].mean()) if "temperature" in w24.columns and len(w24) >= 6 else np.nan
        )
        row["blh_mean_24h"] = (
            float(w24["boundary_layer_height"].mean())
            if "boundary_layer_height" in w24.columns and len(w24) >= 6
            else np.nan
        )
        row["pressure_change_24h"] = row["pressure"] - _w("pressure", target_t - pd.Timedelta(hours=24))

        hr = float(target_t.hour)
        doy = float(target_t.dayofyear)
        row["hour_sin"], row["hour_cos"] = math.sin(2 * math.pi * hr / 24.0), math.cos(2 * math.pi * hr / 24.0)
        row["doy_sin"], row["doy_cos"] = math.sin(2 * math.pi * doy / 366.0), math.cos(2 * math.pi * doy / 366.0)
        row["is_weekend"] = 1.0 if target_t.dayofweek >= 5 else 0.0
        row["heating_season"] = 1.0 if target_t.month in (10, 11, 12, 1, 2, 3) else 0.0
        row["latitude"], row["longitude"] = lat, lon

        med = (bundle.get("medians") or {}).get(h_int) or (bundle.get("medians") or {}).get(str(h_int)) or {}
        X = pd.DataFrame([{f: row.get(f, np.nan) for f in features}], columns=features)
        X = X.fillna({f: med.get(f, 0.0) for f in features}).astype(np.float32)

        p = _predict_models(models, X)[0]
        idx = int(np.argmax(p))
        m_info = metrics_2024.get(h_int) or metrics_2024.get(str(h_int)) or {}
        out.append({
            "horizon_hours": h_int,
            "time": target_t.strftime("%Y-%m-%dT%H:%M"),
            "base_time": t0.strftime("%Y-%m-%dT%H:%M"),
            "model": {
                "predicted_class": CLASS_LABELS[idx],
                "predicted_key": CLASS_KEYS[idx],
                "probabilities": {CLASS_LABELS[i]: float(p[i]) for i in range(len(CLASS_LABELS))},
            },
            "offline_accuracy": float(m_info["acc"]) if "acc" in m_info else None,
        })
    return out
