"""Statystyki historyczne i korelacje liczone z wielu lat danych godzinowych (GIOŚ)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.air_quality import CLASS_LABELS, classify_pm25
from app.services.features import FEATURE_LABELS, build_features, history_tables

MONTHS_PL = ["sty", "lut", "mar", "kwi", "maj", "cze", "lip", "sie", "wrz", "paź", "lis", "gru"]
WEEKDAYS_PL = ["pon", "wt", "śr", "czw", "pt", "sob", "nd"]

# Cechy z sygnałem (jak w treningu); słabsze korelacje pogody zostają — to fizyka, nie ozdoba.
CORR_CANDIDATES = [
    "temperature",
    "humidity",
    "wind_speed",
    "pressure",
    "precipitation",
    "cloud_cover",
    "blh",
    "blh_mean_24h",
    "wind_mean_24h",
    "temp_change_24h",
    "pressure_change_24h",
    "heating_season",
    "pm_lag",
    "pm_mean_24",
    "no2_lag",
    "cams_pm2_5",
]

CORR_LABELS = {
    **FEATURE_LABELS,
    "pm2_5": "PM2.5 (pomiar GIOŚ)",
    "cams_pm2_5": "PM2.5 (model CAMS)",
}

INTERPRETATION_PL = (
    "Dla pogody i PM2.5 z pomiaru GIOŚ typowe |r| Pearsona to około 0,3–0,45 — to realny zakres, "
    "a nie błąd danych; silniejszy liniowy sygnał dają zwykle lagi pomiaru i model CAMS jako cecha pomocnicza."
)


def _r(value, digits: int = 2):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return round(float(value), digits)


def _hourly(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    data["time"] = pd.to_datetime(data["time"])
    return data


def _attach_history_features(data: pd.DataFrame) -> pd.DataFrame:
    """Lagi PM2.5/NO2/PM10 jak przy budowie cech modelu."""
    grid = data.set_index("time").sort_index()
    pollutants = grid[["pm2_5"]].copy()
    for name in ("no2", "pm10"):
        if name in grid.columns:
            pollutants[name] = grid[name]
    history = history_tables(pollutants)[1]
    for column in history.columns:
        grid[column] = history[column]
    grid["history_age"] = (~history["pm_lag"].isna()).astype(float)
    return grid.reset_index()


def _prune_columns(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Usuń wyłącznie stałe lub w 100% zduplikowane kolumny."""
    cols: list[str] = []
    for name in table.columns:
        if table[name].nunique(dropna=True) <= 1:
            continue
        cols.append(name)
    unique: list[str] = []
    signatures: dict[tuple, str] = {}
    for name in cols:
        signature = tuple(np.round(table[name].fillna(-999_999).to_numpy(dtype=float), 4))
        if signature in signatures:
            continue
        signatures[signature] = name
        unique.append(name)
    return table[unique], unique


def history_summary(frame: pd.DataFrame) -> dict:
    data = _hourly(frame)
    pm = data.dropna(subset=["pm2_5"]).copy()
    pm["year"] = pm["time"].dt.year
    pm["month"] = pm["time"].dt.month
    pm["date"] = pm["time"].dt.normalize()

    daily = pm.groupby("date")["pm2_5"].agg(["mean", "count"])
    daily = daily[daily["count"] >= 18]["mean"]
    daily_frame = daily.rename("pm").reset_index()
    daily_frame["year"] = daily_frame["date"].dt.year
    daily_frame["month"] = daily_frame["date"].dt.month
    daily_frame["cls"] = daily_frame["pm"].map(classify_pm25)

    years = []
    for year, group in daily_frame.groupby("year"):
        n = len(group)
        shares = [float((group["cls"] == i).mean()) for i in range(len(CLASS_LABELS))]
        worst = group.loc[group["pm"].idxmax()]
        years.append(
            {
                "year": int(year),
                "days": int(n),
                "mean": _r(group["pm"].mean()),
                "median": _r(group["pm"].median()),
                "p95": _r(group["pm"].quantile(0.95)),
                "max_day": _r(worst["pm"]),
                "max_date": worst["date"].date().isoformat(),
                "days_over_15": int((group["pm"] > 15).sum()),
                "days_over_35": int((group["pm"] > 35).sum()),
                "shares": {CLASS_LABELS[i]: _r(shares[i], 4) for i in range(len(shares))},
            }
        )

    monthly = daily_frame.groupby(["year", "month"])["pm"].mean()
    monthly_series = {}
    for year in sorted(daily_frame["year"].unique()):
        monthly_series[str(int(year))] = [
            _r(monthly.get((year, m))) for m in range(1, 13)
        ]

    typical = [_r(daily_frame.loc[daily_frame["month"] == m, "pm"].mean()) for m in range(1, 13)]

    pm["hour"] = pm["time"].dt.hour
    pm["weekday"] = pm["time"].dt.dayofweek
    by_hour = [_r(pm.loc[pm["hour"] == h, "pm2_5"].mean()) for h in range(24)]
    by_weekday = [_r(pm.loc[pm["weekday"] == d, "pm2_5"].mean()) for d in range(7)]

    heating = daily_frame["month"].isin([10, 11, 12, 1, 2, 3])
    season = {
        "heating": _r(daily_frame.loc[heating, "pm"].mean()),
        "other": _r(daily_frame.loc[~heating, "pm"].mean()),
    }

    trend = None
    full = [y for y in years if y["days"] >= 300]
    if len(full) >= 2 and full[0]["mean"]:
        change = (full[-1]["mean"] - full[0]["mean"]) / full[0]["mean"]
        trend = {
            "from_year": full[0]["year"],
            "to_year": full[-1]["year"],
            "change_pct": _r(change * 100, 1),
        }

    return {
        "years": years,
        "monthly": monthly_series,
        "typical_month": typical,
        "months": MONTHS_PL,
        "by_hour": by_hour,
        "by_weekday": by_weekday,
        "weekdays": WEEKDAYS_PL,
        "season": season,
        "trend": trend,
        "period_start": pm["time"].min().date().isoformat() if len(pm) else None,
        "period_end": pm["time"].max().date().isoformat() if len(pm) else None,
        "n_hours": int(len(pm)),
        "n_rows": int(len(data)),
    }


def correlation_summary(frame: pd.DataFrame, meta: dict | None = None) -> dict:
    data = _hourly(frame)
    full_index = pd.date_range(data["time"].min(), data["time"].max(), freq="h")
    data = data.set_index("time").reindex(full_index).rename_axis("time").reset_index()
    data = _attach_history_features(data)

    feats = build_features(data)
    table = pd.DataFrame(index=data.index)
    for name in CORR_CANDIDATES:
        if name == "cams_pm2_5":
            if "cams_pm2_5" in data.columns:
                table[name] = data["cams_pm2_5"]
        elif name in feats.columns:
            table[name] = feats[name]
    table["pm2_5"] = data["pm2_5"]

    table = table.dropna(subset=["pm2_5", "temperature", "wind_speed", "pressure", "humidity"])
    if len(table) < 200:
        raise ValueError("Za mało danych GIOŚ, żeby policzyć korelacje.")

    table, column_names = _prune_columns(table)
    if "pm2_5" not in column_names:
        raise ValueError("Brak zmiennej docelowej PM2.5 (pomiar GIOŚ).")

    feature_names = [n for n in CORR_CANDIDATES if n in column_names and n != "pm2_5"]
    for name in column_names:
        if name not in feature_names and name != "pm2_5":
            feature_names.append(name)
    order = feature_names + ["pm2_5"]

    pearson = table[order].corr(method="pearson")
    spearman = table[order].corr(method="spearman")

    with_pm = [
        {
            "feature": name,
            "label": CORR_LABELS.get(name, name),
            "pearson": _r(pearson.loc[name, "pm2_5"], 3),
            "spearman": _r(spearman.loc[name, "pm2_5"], 3),
        }
        for name in feature_names
    ]
    with_pm.sort(key=lambda item: abs(item["spearman"] or 0), reverse=True)

    matrix = {
        "names": order,
        "labels": [CORR_LABELS.get(n, n) for n in order],
        "values": [[_r(pearson.loc[a, b], 3) for b in order] for a in order],
    }

    sample = table.sample(min(500, len(table)), random_state=7)
    scatter = {
        "wind": [
            {"x": _r(x), "y": _r(y)} for x, y in zip(sample["wind_speed"], sample["pm2_5"])
        ],
        "temperature": [
            {"x": _r(x), "y": _r(y)} for x, y in zip(sample["temperature"], sample["pm2_5"])
        ],
    }

    def binned(column: str, edges: list[float], names: list[str]) -> list[dict]:
        cut = pd.cut(table[column], bins=edges, labels=names, include_lowest=True)
        out = []
        for name in names:
            part = table.loc[cut == name, "pm2_5"]
            out.append(
                {
                    "bin": name,
                    "mean": _r(part.mean()),
                    "n": int(len(part)),
                    "share_over_35": _r((part > 35).mean(), 4) if len(part) else None,
                }
            )
        return out

    return {
        "with_pm25": with_pm,
        "matrix": matrix,
        "scatter": scatter,
        "by_wind": binned(
            "wind_speed",
            [-0.1, 5, 10, 15, 20, 30, 500],
            ["0–5", "5–10", "10–15", "15–20", "20–30", "30+"],
        ),
        "by_temperature": binned(
            "temperature",
            [-100, -5, 0, 5, 10, 15, 20, 100],
            ["< -5", "-5–0", "0–5", "5–10", "10–15", "15–20", "20+"],
        ),
        "n_hours": int(len(table)),
        "n_rows": int(meta.get("n_rows", len(frame)) if meta else len(frame)),
        "interpretation": INTERPRETATION_PL,
        "source": meta,
    }