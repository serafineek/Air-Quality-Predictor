"""Prognoza KLASY dobowej średniej PM2.5 na 1-5 dni: zespół modeli-specjalistów per horyzont.

W odróżnieniu od modelu godzinowego (usrednianego do dób) ten model uczył się wprost
na dobowych agregatach: klasa dobowej średniej PM2.5 (Dobry/Umiarkowany/Niebezpieczny)
z cech znanych na koniec ostatniej pełnej doby pomiarowej I:
- pogoda na dzień D (prognoza Open-Meteo, agregaty dobowe + cykl noc/poranek),
- prognoza CAMS na dzień D (dzienna średnia PM2.5/PM10/NO2) z debiasingiem
  (obciazenie CAMS per miasto-miesiac, blad CAMS w dobie I, anomalia wobec klimatologii),
- historia pomiarow GIOŚ (doby I, I-1, I-2, srednie 3/7-dniowe, trend, dni >35, sucha seria),
- kalendarz (dzien tygodnia, sezon grzewczy, HDD, swieta, ferie).

Wytrenowany na pomiarach GIOŚ 2016-2024 (6 miast) w uczciwym protokole chronologicznym
(ocena na 2024 bez wycieku), douczony na pelnym zakresie po zamknieciu ewaluacji.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import erf

from app.config import settings
from app.services.air_quality import CLASS_KEYS, CLASS_LABELS, level_payload

logger = logging.getLogger(__name__)

BUNDLE_NAME = "daily_ensemble.joblib"
BUNDLE_PATH = Path(settings.MODELS_DIR) / BUNDLE_NAME
BUNDLED_FALLBACK_PATH = Path(settings.BUNDLED_MODELS_DIR) / BUNDLE_NAME
LOG15 = math.log1p(15.0)
LOG35 = math.log1p(35.0)
NIGHT_HOURS = {22, 23, 0, 1, 2, 3, 4, 5}
MORNING_HOURS = {6, 7, 8, 9}
AFTERNOON_HOURS = {12, 13, 14, 15, 16, 17}
EVENING_HOURS = {18, 19, 20, 21, 22, 23}
MAX_HORIZON = 5

_bundle_cache: tuple[str, float, dict] | None = None
BUNDLE_TTL = 3600.0


def load_daily_bundle() -> dict | None:
    """Zespół modeli dobowych z dysku (kesz po mtime; fallback do /app/bundled_models na Azure)."""
    global _bundle_cache
    path = BUNDLE_PATH if BUNDLE_PATH.is_file() else BUNDLED_FALLBACK_PATH
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    key = str(path)
    if _bundle_cache and _bundle_cache[0] == key and _bundle_cache[1] == mtime:
        return _bundle_cache[2]
    try:
        bundle = joblib.load(path)
    except OSError:
        return None
    _bundle_cache = (key, mtime, bundle)
    return bundle


def _easter(year: int) -> pd.Timestamp:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year, month, day)


def _holidays(year: int) -> set[pd.Timestamp]:
    e = _easter(year)
    fixed = [(1, 1), (1, 6), (5, 1), (5, 3), (8, 15), (11, 1), (11, 11), (12, 25), (12, 26)]
    days = {pd.Timestamp(year, m, d) for m, d in fixed}
    days |= {e + pd.Timedelta(days=1), e + pd.Timedelta(days=60)}
    return days


HOLIDAYS = set().union(*(_holidays(y) for y in range(2020, 2031)))


def daily_weather(frame: pd.DataFrame) -> pd.DataFrame:
    """Agregaty dobowe z godzinowej ramki pogody - dokładnie jak w zbiorze treningowym."""
    f = frame.copy()
    f["date"] = f["time"].dt.normalize()
    wd = np.deg2rad(pd.to_numeric(f.get("wind_direction"), errors="coerce").to_numpy(dtype=float))
    f["w_sin"] = np.sin(wd) * f["wind_speed"]
    f["w_cos"] = np.cos(wd) * f["wind_speed"]
    night = f["time"].dt.hour.isin(NIGHT_HOURS)
    morning = f["time"].dt.hour.isin(MORNING_HOURS)

    agg = f.groupby("date").agg(
        w_temp=("temperature", "mean"), w_temp_min=("temperature", "min"),
        w_temp_max=("temperature", "max"),
        w_hum=("humidity", "mean"), w_hum_max=("humidity", "max"),
        w_wind=("wind_speed", "mean"), w_wind_max=("wind_speed", "max"),
        w_wind_min=("wind_speed", "min"),
        w_pres=("pressure", "mean"),
        w_rain=("precipitation", "sum"),
        w_rain_hours=("precipitation", lambda s: (s > 0.1).sum()),
        w_cloud=("cloud_cover", "mean"),
        w_blh=("boundary_layer_height", "mean"), w_blh_min=("boundary_layer_height", "min"),
        w_sw=("shortwave_radiation", "sum"),
        w_sin=("w_sin", "mean"), w_cos=("w_cos", "mean"),
    ).reset_index()

    n = f[night].groupby("date").agg(
        w_blh_night=("boundary_layer_height", "mean"),
        w_blh_night_min=("boundary_layer_height", "min"),
        w_wind_night=("wind_speed", "mean"),
        w_wind_night_min=("wind_speed", "min"),
        w_temp_night=("temperature", "mean"),
        w_hum_night=("humidity", "mean"),
    ).reset_index()
    m = f[morning].groupby("date").agg(
        w_blh_morning=("boundary_layer_height", "mean"),
        w_wind_morning=("wind_speed", "mean"),
    ).reset_index()
    agg = agg.merge(n, on="date", how="left").merge(m, on="date", how="left")
    for partial, full in [
        ("w_blh_night", "w_blh"), ("w_blh_night_min", "w_blh_min"),
        ("w_blh_morning", "w_blh"), ("w_wind_night", "w_wind"),
        ("w_wind_night_min", "w_wind_min"), ("w_wind_morning", "w_wind"),
        ("w_temp_night", "w_temp"), ("w_hum_night", "w_hum"),
    ]:
        agg[partial] = agg[partial].fillna(agg[full])
    agg["w_temp_amp"] = agg["w_temp_max"] - agg["w_temp_min"]
    agg["w_inversion"] = (1 / (1 + agg["w_blh_night_min"].clip(lower=1))) \
        * (1 / (1 + agg["w_wind_night_min"]))
    # bezpieczne cechy sub-dobowe V3 (bez surowego BLH max/amp - toksyczne w treningu)
    aft = f[f["time"].dt.hour.isin(AFTERNOON_HOURS)].groupby("date").agg(
        temp_aft=("temperature", "mean"),
    ).reset_index()
    eve = f[f["time"].dt.hour.isin(EVENING_HOURS)].groupby("date").agg(
        temp_eve=("temperature", "mean"),
        rain_eve=("precipitation", "sum"),
        wind_eve_min=("wind_speed", "min"),
    ).reset_index()
    extra = f.groupby("date").agg(sw_max=("shortwave_radiation", "max")).reset_index()
    nmax = f[f["time"].dt.hour.isin(NIGHT_HOURS)].groupby("date").agg(
        hum_night_max=("humidity", "max"),
    ).reset_index()
    t06 = f[f["time"].dt.hour.isin(MORNING_HOURS)].groupby("date").agg(
        temp_06=("temperature", "first"),
    ).reset_index()
    agg = agg.merge(aft, on="date", how="left").merge(eve, on="date", how="left")
    agg = agg.merge(extra, on="date", how="left").merge(nmax, on="date", how="left")
    agg = agg.merge(t06, on="date", how="left")
    return agg


def daily_cams(air: dict | None) -> pd.DataFrame:
    """Dobowe średnie PM2.5/PM10/NO2 z prognozy CAMS (z przeszłością, do błędów w dobie I)."""
    hourly = (air or {}).get("hourly") or {}
    if not hourly.get("time") or not hourly.get("pm2_5"):
        return pd.DataFrame(columns=["date", "cams_pm", "cams_pm10", "cams_no2"])
    f = pd.DataFrame({
        "time": pd.to_datetime(hourly["time"]),
        "cams_pm": pd.to_numeric(pd.Series(hourly["pm2_5"]), errors="coerce"),
        "cams_pm10": pd.to_numeric(pd.Series(hourly.get("pm10") or [np.nan] * len(hourly["time"])),
                                 errors="coerce"),
        "cams_no2": pd.to_numeric(
            pd.Series(hourly.get("nitrogen_dioxide") or [np.nan] * len(hourly["time"])),
            errors="coerce"),
    })
    f["date"] = f["time"].dt.normalize()
    hr = f["time"].dt.hour
    agg = f.groupby("date")[["cams_pm", "cams_pm10", "cams_no2"]].mean().reset_index()
    slicer = [
        ("cams_night", NIGHT_HOURS), ("cams_morning", MORNING_HOURS),
        ("cams_aft", AFTERNOON_HOURS), ("cams_eve", EVENING_HOURS),
    ]
    for name, hours in slicer:
        s = f[hr.isin(hours)].groupby("date")["cams_pm"].mean().reset_index()
        s = s.rename(columns={"cams_pm": name})
        agg = agg.merge(s, on="date", how="left")
    for name, hours in (
        ("cams_no2_night", NIGHT_HOURS),
        ("cams_no2_morning", MORNING_HOURS),
        ("cams_no2_eve", EVENING_HOURS),
    ):
        s = f[hr.isin(hours)].groupby("date")["cams_no2"].mean().reset_index()
        s = s.rename(columns={"cams_no2": name})
        agg = agg.merge(s, on="date", how="left")
    mm = f.groupby("date")["cams_pm"].agg(cams_min="min", cams_max="max").reset_index()
    agg = agg.merge(mm, on="date", how="left")
    agg["cams_amp"] = agg["cams_max"] - agg["cams_min"]
    agg["cams_night_share"] = agg["cams_night"] / agg["cams_pm"].clip(lower=1)
    return agg


def oth_cams_daily(items: list[dict], names: list[str], exclude: str | None) -> pd.DataFrame:
    """Średnia dobowa CAMS PM2.5 po miastach treningowych z wyłączeniem `exclude`.

    Wejście: surowe odpowiedzi prognozy CAMS per punkt (kolejność = `names`).
    Wyjście: ramka (date, cams_pm) - odpowiednik cechy oth_cams_d z treningu.
    """
    frames = []
    for item, name in zip(items, names):
        if name == exclude:
            continue
        d = daily_cams(item)
        if not d.empty:
            frames.append(d[["date", "cams_pm"]])
    if not frames:
        return pd.DataFrame(columns=["date", "cams_pm"])
    merged = pd.concat(frames, ignore_index=True)
    return merged.groupby("date")["cams_pm"].mean().reset_index()


def build_daily_rows(
    bundle: dict,
    city: str,
    lat: float,
    lon: float,
    weather: pd.DataFrame,
    cams: pd.DataFrame,
    history: pd.DataFrame,
    past_weather: pd.DataFrame,
    oth_cams: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Wiersze cech (po jednym na dzień docelowy) - definicje identyczne jak w treningu.

    history: dobowe średnie pomiarów GIOŚ (kolumny pm2_5[, no2, pm10], indeks=data).
    past_weather: dobowe agregaty pogody z dni przeszłych (kolumna w_rain).
    oth_cams: dobowe średnie CAMS PM2.5 pozostałych miast treningowych (date, cams_pm).
    """
    today = pd.Timestamp.now(tz="Europe/Warsaw").tz_localize(None).normalize()
    hist = history.sort_index()
    complete = hist[hist.index < today]["pm2_5"].dropna()
    if complete.empty:
        return pd.DataFrame()
    issue_day = complete.index.max()
    if (today - issue_day).days > 2:
        return pd.DataFrame()  # zbyt stara historia stacji -> nie produkuj nieaktualnej prognozy
    pm = hist["pm2_5"]

    def pm_at(day: pd.Timestamp) -> float:
        return float(pm.get(day, np.nan))

    cams_by_date = cams.set_index("date")["cams_pm"] if not cams.empty \
        else pd.Series(dtype=float)

    def cams_at(day: pd.Timestamp) -> float:
        v = cams_by_date.get(day, np.nan)
        return float(v) if v is not None else np.nan

    day1 = pd.Timedelta(days=1)
    row0 = {
        "pm_i0": pm_at(issue_day),
        "pm_i1": pm_at(issue_day - day1),
        "pm_i2": pm_at(issue_day - 2 * day1),
        "pm_i3": pm_at(issue_day - 3 * day1),
        "pm_mean3": pm.loc[issue_day - 2 * day1:issue_day].tail(3).mean(),
        "pm_mean7": pm.loc[issue_day - 6 * day1:issue_day].tail(7).mean(),
        "pm_mean14": pm.loc[issue_day - 13 * day1:issue_day].tail(14).mean(),
        "pm_mean21": pm.loc[issue_day - 20 * day1:issue_day].tail(21).mean(),
        "pm_std14": pm.loc[issue_day - 13 * day1:issue_day].tail(14).std(),
        "pm_ewm10": float(pm.loc[:issue_day].ewm(halflife=10, min_periods=2).mean().iloc[-1]),
        "pm_trend7": pm_at(issue_day) - pm_at(issue_day - 7 * day1),
        "pm_max3_i0": pm.loc[issue_day - 2 * day1:issue_day].tail(3).max(),
        "pm_haz5_i0": float(pm.loc[issue_day - 4 * day1:issue_day].gt(35).sum()),
        "no2_i0": float(hist["no2"].get(issue_day, np.nan)) if "no2" in hist else np.nan,
        "pm10_i0": float(hist["pm10"].get(issue_day, np.nan)) if "pm10" in hist else np.nan,
        "pm_night_i0": float(hist["pm_night"].get(issue_day, np.nan))
        if "pm_night" in hist else np.nan,
        "pm_morning_i0": float(hist["pm_morning"].get(issue_day, np.nan))
        if "pm_morning" in hist else np.nan,
        "pm_eve_i0": float(hist["pm_eve"].get(issue_day, np.nan)) if "pm_eve" in hist else np.nan,
        "pm_max_i0": float(hist["pm_max_hour"].get(issue_day, np.nan))
        if "pm_max_hour" in hist else np.nan,
    }
    cams_i0 = cams_at(issue_day)
    cams_i1 = cams_at(issue_day - day1)
    cams_i2 = cams_at(issue_day - 2 * day1)
    errs = [cams_at(issue_day - k * day1) - pm_at(issue_day - k * day1) for k in (0, 1, 2)]
    row0["cams_mean3_i"] = float(np.nanmean([cams_i0, cams_i1, cams_i2]))
    row0["cams_err_mean3_i"] = float(np.nanmean(errs))
    cams_by_full = cams.set_index("date") if not cams.empty else pd.DataFrame()

    def cams_col(day: pd.Timestamp, col: str) -> float:
        if cams_by_full.empty or day not in cams_by_full.index or col not in cams_by_full:
            return np.nan
        return float(cams_by_full.loc[day, col])

    row0["cams_night_i0"] = cams_col(issue_day, "cams_night")
    row0["cams_eve_i0"] = cams_col(issue_day, "cams_eve")
    row0["cams_night_err_i0"] = row0["cams_night_i0"] - row0["pm_night_i0"]
    row0["cams_eve_err_i0"] = row0["cams_eve_i0"] - row0["pm_eve_i0"]
    if not hist.empty:
        if "no2_eve" in hist.columns:
            row0["no2_eve_i0"] = float(hist["no2_eve"].get(issue_day, np.nan))
        if "no2_morning" in hist.columns:
            row0["no2_morning_i0"] = float(hist["no2_morning"].get(issue_day, np.nan))
        if "pm10_eve" in hist.columns:
            row0["pm10_eve_i0"] = float(hist["pm10_eve"].get(issue_day, np.nan))
    row0["cams_no2_eve_i0"] = cams_col(issue_day, "cams_no2_eve")
    nev = row0.get("no2_eve_i0", np.nan)
    row0["cams_no2_eve_err_i0"] = (
        row0["cams_no2_eve_i0"] - nev if isinstance(nev, float) and pd.notna(nev) else np.nan
    )

    # Przyczynowy adaptacyjny debiasing CAMS (ostatnie 7/14/21 dób i EWM do doby wystawienia I)
    past_idx = pd.date_range(issue_day - 20 * day1, issue_day, freq="D")
    pm_hist_s = pm.reindex(past_idx)
    cams_hist_s = cams_by_date.reindex(past_idx) if not cams_by_date.empty else pd.Series(np.nan, index=past_idx)
    err_s = cams_hist_s - pm_hist_s
    ratio_s = (pm_hist_s / cams_hist_s.clip(lower=1.0)).clip(0.2, 4.0)

    def _tail_stat(series: pd.Series, window: int, min_p: int, agg: str) -> float:
        sub = series.tail(window).dropna()
        if len(sub) < min_p:
            return np.nan
        return float(sub.median() if agg == "median" else sub.mean())

    def _ewm_last(series: pd.Series, hl: int, min_p: int) -> float:
        if series.notna().sum() < min_p:
            return np.nan
        val = series.ewm(halflife=hl, min_periods=min_p).mean().iloc[-1]
        return float(val) if pd.notna(val) else np.nan

    b7 = _tail_stat(err_s, 7, 3, "mean")
    b14 = _tail_stat(err_s, 14, 5, "mean")
    b21 = _tail_stat(err_s, 21, 7, "mean")
    b_ewm = _ewm_last(err_s, 10, 3)
    b_ewm5 = _ewm_last(err_s, 5, 2)
    r7 = _tail_stat(ratio_s, 7, 3, "median")
    r14 = _tail_stat(ratio_s, 14, 5, "median")
    r21 = _tail_stat(ratio_s, 21, 7, "median")
    r_ewm = _ewm_last(ratio_s, 10, 3)
    r_ewm5 = _ewm_last(ratio_s, 5, 2)

    r21_eff = next((v for v in (r21, r14, r7, r_ewm5) if pd.notna(v)), 1.0)
    r_ewm_eff = r_ewm if pd.notna(r_ewm) else r21_eff
    r5_eff = r_ewm5 if pd.notna(r_ewm5) else r21_eff
    b21_eff = next((v for v in (b21, b14, b7, b_ewm5) if pd.notna(v)), 0.0)
    b_ewm_eff = b_ewm if pd.notna(b_ewm) else b21_eff
    b5_eff = b_ewm5 if pd.notna(b_ewm5) else b21_eff

    no2_hist_s = hist["no2"].reindex(past_idx) if "no2" in hist else pd.Series(np.nan, index=past_idx)
    cams_no2_s = (
        cams_by_full["cams_no2"].reindex(past_idx)
        if not cams_by_full.empty and "cams_no2" in cams_by_full
        else pd.Series(np.nan, index=past_idx)
    )
    nr21 = _tail_stat((no2_hist_s / cams_no2_s.clip(lower=1.0)).clip(0.2, 4.0), 21, 5, "median")
    nr21_eff = nr21 if pd.notna(nr21) else 1.0

    row0["log_pm_i0"] = math.log1p(max(row0["pm_i0"], 0.0)) if pd.notna(row0["pm_i0"]) else np.nan
    row0["log_pm_mean3"] = math.log1p(max(row0["pm_mean3"], 0.0)) if pd.notna(row0["pm_mean3"]) else np.nan
    row0["log_pm_mean7"] = math.log1p(max(row0["pm_mean7"], 0.0)) if pd.notna(row0["pm_mean7"]) else np.nan

    # sucha seria: kolejne dni bez deszczu wstecz od dnia wystawienia
    dry_days = 0.0
    if not past_weather.empty:
        rain = past_weather.set_index("date")["w_rain"].sort_index()
        day = issue_day
        while float(rain.get(day, 1.0)) < 0.5:
            dry_days += 1.0
            day -= pd.Timedelta(days=1)
            if dry_days > 60:
                break

    tables = bundle.get("tables", {})
    bias_cm = tables.get("bias_cm", {})
    clim_pm = tables.get("clim_pm", {})
    clim_cams = tables.get("clim_cams", {})

    weather_by_date = weather.set_index("date")
    oth_by_date = (oth_cams.set_index("date")["cams_pm"]
                   if oth_cams is not None and not oth_cams.empty
                   else pd.Series(dtype=float))

    rows = []
    for _, wd in weather.iterrows():
        day = wd["date"]
        h = (day - issue_day).days
        if not 1 <= h <= MAX_HORIZON:
            continue
        cams_d = cams[cams["date"] == day]
        if cams_d.empty:
            # Open-Meteo CAMS bywa puste przy limicie żądań - wiersz z NaN, mediany w predict_daily.
            cams_pm = cams_pm10 = cams_no2 = np.nan
        else:
            cams_pm = float(cams_d["cams_pm"].iloc[0])
            cams_pm10 = float(cams_d["cams_pm10"].iloc[0])
            cams_no2 = float(cams_d["cams_no2"].iloc[0])
        month = int(day.month)
        bias = bias_cm.get((city, month), tables.get("bias_all", 0.0))
        clim_p = clim_pm.get((city, month), tables.get("clim_pm_all", np.nan))
        clim_c = clim_cams.get((city, month), tables.get("clim_cams_all", np.nan))

        r = {k: float(wd.get(k, np.nan)) for k in (
            "w_temp", "w_temp_min", "w_temp_max", "w_temp_amp", "w_hum", "w_hum_max",
            "w_wind", "w_wind_max", "w_wind_min", "w_pres", "w_rain", "w_rain_hours",
            "w_cloud", "w_blh", "w_blh_min", "w_sw", "w_blh_night", "w_blh_night_min",
            "w_wind_night", "w_wind_night_min", "w_temp_night", "w_hum_night",
            "w_blh_morning", "w_wind_morning", "w_inversion", "w_sin", "w_cos")}
        r.update(row0)
        r["cams_pm"] = cams_pm
        r["cams_pm10"] = cams_pm10
        r["cams_no2"] = cams_no2
        r["cams_ratio"] = (
            cams_pm10 / max(cams_pm, 1.0)
            if pd.notna(cams_pm) and pd.notna(cams_pm10)
            else np.nan
        )
        r["cams_i0"] = cams_i0
        r["cams_i1"] = cams_i1
        r["cams_i2"] = cams_i2
        r["cams_err_i0"] = cams_i0 - r["pm_i0"]
        r["cams_err_i1"] = cams_i1 - r["pm_i1"]
        r["cams_pm_corr"] = cams_pm - r["cams_err_i0"]
        r["cams_pm_deb"] = cams_pm - bias
        r["cams_anom_d"] = cams_pm - clim_c
        r["pm_anom_i0"] = r["pm_i0"] - clim_p
        r["cams_trend"] = cams_pm - cams_i0
        r["dry_days_i0"] = dry_days
        # cechy trajektorii dni I->D (dzień pośredni D-1, D-2 z prognozy)
        r["cams_dm1"] = cams_at(day - day1)
        r["cams_dm2"] = cams_at(day - 2 * day1)
        r["cams_slope1"] = cams_pm - r["cams_dm1"]
        prev = weather_by_date.loc[day - day1] if day - day1 in weather_by_date.index else None
        r["w_prev_blh_night_min"] = float(prev["w_blh_night_min"]) if prev is not None else np.nan
        r["w_prev_wind_night_min"] = float(prev["w_wind_night_min"]) if prev is not None else np.nan
        r["w_prev_rain"] = float(prev["w_rain"]) if prev is not None else np.nan
        r["w_prev_inversion"] = float(prev["w_inversion"]) if prev is not None else np.nan
        # gradient regionalny CAMS (średnia pozostałych miast treningowych)
        oth = oth_by_date.get(day, np.nan)
        r["oth_cams_d"] = float(oth) if oth is not None else np.nan
        r["cams_gap_d"] = cams_pm - r["oth_cams_d"]
        for col in (
            "cams_night", "cams_morning", "cams_aft", "cams_eve",
            "cams_min", "cams_max", "cams_amp", "cams_night_share",
            "cams_no2_night", "cams_no2_morning", "cams_no2_eve",
        ):
            if col in cams_d.columns:
                r[col] = float(cams_d[col].iloc[0])
        for col in (
            "temp_aft", "temp_eve", "rain_eve", "wind_eve_min",
            "hum_night_max", "temp_06", "sw_max",
        ):
            r[col] = float(wd.get(col, np.nan))
        r.update({k: row0[k] for k in (
            "pm_night_i0", "pm_morning_i0", "pm_eve_i0", "pm_max_i0",
            "cams_night_i0", "cams_eve_i0", "cams_night_err_i0", "cams_eve_err_i0",
            "no2_eve_i0", "no2_morning_i0", "pm10_eve_i0",
            "cams_no2_eve_i0", "cams_no2_eve_err_i0",
        ) if k in row0})
        dow = int(day.dayofweek)
        r["dow"] = dow
        r["is_weekend"] = 1.0 if dow >= 5 else 0.0
        r["month"] = month
        r["heating_season"] = 1.0 if month in (10, 11, 12, 1, 2, 3) else 0.0
        r["hdd"] = max(18.0 - (r["w_temp"] if not math.isnan(r["w_temp"]) else 18.0), 0.0)
        wtn = r["w_temp_night"]
        r["hdd_night"] = max(18.0 - (wtn if not math.isnan(wtn) else 18.0), 0.0)
        doy = float(day.dayofyear)
        r["doy_sin"], r["doy_cos"] = math.sin(2 * math.pi * doy / 366), math.cos(2 * math.pi * doy / 366)
        holiday = 1.0 if day.normalize() in HOLIDAYS else 0.0
        r["holiday"] = holiday
        ferie = 1.0 if ((month == 1 and day.day >= 15) or (month == 2 and day.day <= 28)) else 0.0
        r["ferie"] = ferie * (1 - r["is_weekend"]) * (1 - holiday)
        r["lat"], r["lon"] = lat, lon
        city_codes = tables.get("city_codes", {})
        r["city_code"] = float(city_codes.get(city, 0.0))
        wn = r["w_wind_night"] if pd.notna(r["w_wind_night"]) else 2.0
        bn = r["w_blh_night"] if pd.notna(r["w_blh_night"]) else 200.0
        r["stagnation_idx"] = r["hdd_night"] / ((max(wn, 0.0) + 1.0) * (max(bn, 30.0) / 100.0))

        # Adaptacyjne, skalowalnie niezmiennicze cechy CAMS (spójne z treningiem v2)
        if pd.notna(cams_pm):
            r["c_pm_mult21"] = cams_pm * r21_eff
            r["c_pm_mult_ewm"] = cams_pm * r_ewm_eff
            r["c_pm_mult_ewm5"] = cams_pm * r5_eff
            r["c_pm_add21"] = max(cams_pm - b21_eff, 0.0)
            r["c_pm_add_ewm"] = max(cams_pm - b_ewm_eff, 0.0)
            r["c_pm_add_ewm5"] = max(cams_pm - b5_eff, 0.0)
            r["c_pm_blend"] = 0.6 * r["c_pm_mult21"] + 0.4 * r["c_pm_add21"]
            r["c_log_pm_mult"] = math.log1p(max(r["c_pm_mult21"], 0.0))
            r["c_log_pm_blend"] = math.log1p(max(r["c_pm_blend"], 0.0))
            r["c_log_pm_ewm5"] = math.log1p(max(r["c_pm_mult_ewm5"], 0.0))
        else:
            for k in (
                "c_pm_mult21", "c_pm_mult_ewm", "c_pm_mult_ewm5", "c_pm_add21", "c_pm_add_ewm",
                "c_pm_add_ewm5", "c_pm_blend", "c_log_pm_mult", "c_log_pm_blend", "c_log_pm_ewm5",
            ):
                r[k] = np.nan
        for col in (
            "cams_night", "cams_morning", "cams_aft", "cams_eve", "cams_min", "cams_max",
            "cams_dm1", "cams_dm2", "cams_pm10", "oth_cams_d",
        ):
            v = r.get(col, np.nan)
            r[f"adj_{col}"] = v * r21_eff if pd.notna(v) else np.nan
        for col in ("cams_no2", "cams_no2_night", "cams_no2_morning", "cams_no2_eve"):
            v = r.get(col, np.nan)
            r[f"adj_{col}"] = v * nr21_eff if pd.notna(v) else np.nan
        r["adj_cams_slope1"] = r["c_pm_mult21"] - r["adj_cams_dm1"]
        r["adj_cams_trend"] = r["c_pm_mult21"] - r["pm_i0"]
        r["adj_cams_gap_d"] = r["c_pm_mult21"] - r["adj_oth_cams_d"]
        r["adj_cams_amp"] = r["adj_cams_max"] - r["adj_cams_min"]
        ww = r["w_wind"] if pd.notna(r["w_wind"]) else 5.0
        bnm = r["w_blh_night_min"] if pd.notna(r["w_blh_night_min"]) else 100.0
        r["adj_cams_wind"] = r["c_pm_mult21"] / (max(ww, 0.0) + 1.5) if pd.notna(r["c_pm_mult21"]) else np.nan
        r["adj_cams_blh"] = r["c_pm_mult21"] / (max(bnm, 20.0) / 100.0) if pd.notna(r["c_pm_mult21"]) else np.nan

        r["_date"] = day
        r["_h"] = h
        rows.append(r)
    return pd.DataFrame(rows)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))


def _reg_to_proba(mu_log: np.ndarray, sigma_log: float) -> np.ndarray:
    p_le15 = _norm_cdf((LOG15 - mu_log) / sigma_log)
    p_le35 = _norm_cdf((LOG35 - mu_log) / sigma_log)
    out = np.column_stack([
        np.clip(p_le15, 0.0, 1.0),
        np.clip(p_le35 - p_le15, 0.0, 1.0),
        np.clip(1.0 - p_le35, 0.0, 1.0),
    ])
    out = np.clip(out, 1e-6, 1.0)
    return out / out.sum(axis=1, keepdims=True)


def _eval_member(entry: dict, X: pd.DataFrame) -> np.ndarray:
    kind = entry["kind"]
    if kind == "clf":
        return entry["model"].predict_proba(X)
    if kind == "ord":
        p1 = entry["m1"].predict_proba(X)[:, 1]
        p2 = np.minimum(entry["m2"].predict_proba(X)[:, 1], p1)
        out = np.clip(np.column_stack([1.0 - p1, p1 - p2, p2]), 1e-6, 1.0)
        return out / out.sum(axis=1, keepdims=True)
    if kind == "reg":
        return _reg_to_proba(entry["model"].predict(X), float(entry["sigma"]))
    raise ValueError(f"Unknown member kind: {kind}")


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p = math.pi / 180.0
    a = (
        0.5
        - math.cos((lat2 - lat1) * p) / 2.0
        + math.cos(lat1 * p) * math.cos(lat2 * p) * (1.0 - math.cos((lon2 - lon1) * p)) / 2.0
    )
    return 12742.0 * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def nearest_city(bundle: dict, lat: float, lon: float) -> str | None:
    """Najbliższe miasto treningowe (tabele klimatologii per miasto) dla punktów w Polsce."""
    coords = bundle.get("city_coords", {})
    if not coords:
        return None
    best, best_km = None, 1e9
    for name, (clat, clon) in coords.items():
        d_km = _haversine_km(lat, lon, float(clat), float(clon))
        if d_km < best_km:
            best, best_km = name, d_km
    # 450 km pokrywa całą Polskę (w tym Szczecin ~290 km od Gdańska / ~308 km od Wrocławia)
    return best if best_km <= 450.0 else None


def _build_X(group: pd.DataFrame, features: list[str], medians: dict) -> pd.DataFrame:
    fill = {n: medians.get(n, 0.0) for n in features}
    cols: dict[str, pd.Series] = {}
    for name in features:
        if name in group.columns:
            cols[name] = group[name]
        else:
            cols[name] = pd.Series(fill[name], index=group.index)
    return pd.DataFrame(cols, index=group.index)[features].fillna(fill)


def predict_daily(
    bundle: dict,
    city: str | None,
    lat: float,
    lon: float,
    weather_hourly: pd.DataFrame,
    air: dict | None,
    history: pd.DataFrame,
    past_weather_hourly: pd.DataFrame,
    oth_cams: pd.DataFrame | None = None,
) -> dict[str, dict]:
    """Prawdopodobieństwa klas dla kolejnych dób (klucz: data ISO)."""
    weather = daily_weather(weather_hourly)
    cams = daily_cams(air)
    past = daily_weather(past_weather_hourly) if not past_weather_hourly.empty \
        else pd.DataFrame(columns=["date", "w_rain"])
    rows = build_daily_rows(bundle, city, lat, lon, weather, cams, history, past, oth_cams)
    if rows.empty:
        return {}

    medians = bundle.get("medians", {})
    is_v2 = bundle.get("version") == 2
    out = {}

    for h, group in rows.groupby("_h"):
        h_int = int(h)
        if is_v2:
            ac_models = bundle["models_ac"].get(h_int) or bundle["models_ac"].get(str(h_int))
            wg_models = bundle["models_wg"].get(h_int) or bundle["models_wg"].get(str(h_int))
            if not ac_models or not wg_models:
                continue
            X_ac = _build_X(group, bundle["features_ac"], medians)
            X_wg = _build_X(group, bundle["features_wg"], medians)
            p_ac = np.mean([_eval_member(m, X_ac) for m in ac_models], axis=0)
            p_wg = np.mean([_eval_member(m, X_wg) for m in wg_models], axis=0)
            w_by_h = bundle.get("blend_w_ac_by_h") or {}
            w_ac = float(
                w_by_h.get(h_int, w_by_h.get(str(h_int), bundle.get("blend_w_ac", 0.55)))
            )
            w_wg = 1.0 - w_ac
            has_cams = group["cams_pm"].notna().to_numpy()
            probs = np.zeros_like(p_wg)
            for idx_row in range(len(group)):
                if has_cams[idx_row]:
                    p = np.exp(
                        w_ac * np.log(np.clip(p_ac[idx_row], 1e-6, 1.0))
                        + w_wg * np.log(np.clip(p_wg[idx_row], 1e-6, 1.0))
                    )
                    probs[idx_row] = p / p.sum()
                else:
                    probs[idx_row] = p_wg[idx_row]
        else:
            models = bundle["models"].get(h_int) or bundle["models"].get(str(h_int))
            if not models:
                continue
            X = _build_X(group, bundle["features"], medians)
            probs = np.mean([m.predict_proba(X) for m in models], axis=0)

        for (_, r), p in zip(group.iterrows(), probs):
            idx = int(np.argmax(p))
            out[r["_date"].strftime("%Y-%m-%d")] = {
                "model": {
                    "predicted_class": CLASS_LABELS[idx],
                    "predicted_key": CLASS_KEYS[idx],
                    "probabilities": {
                        CLASS_LABELS[i]: float(p[i]) for i in range(len(CLASS_LABELS))
                    },
                },
                "horizon": h_int,
            }
    return out
