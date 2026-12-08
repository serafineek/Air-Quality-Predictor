"""Eksperyment 3: czy prognoza 'do przodu' moze byc lepsza, gdy dodamy CAMS jako ceche.

CAMS (model z inwentarzami emisji i chemia) jako wejscie; cel = klasa GIOŚ (pomiar).
UWAGA UCZCIWA: archiwum CAMS to analiza/reanaliza (asymiluje pomiary), wiec wynik jest
OPTYMISTYCZNYM OGRANICZENIEM - w produkcji dostepna bylaby prognoza CAMS (slabsza).
Podzial chronologiczny jak w aplikacji (test = rok 2024, 7 dni przerwy).
Pobiera tylko API jakosci powietrza (pogoda juz jest w base_training.csv), z backoffem na 429.
"""
import asyncio
import time

import httpx
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

RANDOM_STATE = 42
TEST_DAYS = 365
GAP_DAYS = 7
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def classify(v):
    return np.where(v <= 15, 0, np.where(v <= 35, 1, 2)).astype(int)


async def fetch_city_cams(client, city, lat, lon):
    """CAMS hourly dla miasta, kawalkami po 365 dni, retry z backoffem na 429."""
    frames = []
    start = pd.Timestamp("2021-12-04").date()
    end = pd.Timestamp("2024-12-31").date()
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + pd.Timedelta(days=364), end)
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": cursor.isoformat(), "end_date": chunk_end.isoformat(),
            "hourly": "pm2_5,pm10,nitrogen_dioxide", "timezone": "UTC",
        }
        for attempt in range(6):
            try:
                r = await client.get(AIR_URL, params=params)
                if r.status_code == 429:
                    wait = 15 * (attempt + 1)
                    print(f"  429 przy {city} {cursor}, czekam {wait}s")
                    await asyncio.sleep(wait)
                    continue
                r.raise_for_status()
                h = r.json().get("hourly") or {}
                frames.append(pd.DataFrame({
                    "time": pd.to_datetime(h["time"]),
                    "cams_pm": h.get("pm2_5"),
                    "cams_pm10": h.get("pm10"),
                    "cams_no2": h.get("nitrogen_dioxide"),
                }))
                break
            except httpx.HTTPError as exc:
                if attempt == 5:
                    raise
                await asyncio.sleep(10 * (attempt + 1))
        await asyncio.sleep(1.5)
        cursor = chunk_end + pd.Timedelta(days=1)
    c = pd.concat(frames, ignore_index=True)
    c["city"] = city
    return c


async def fetch_all_cams(df):
    parts = []
    async with httpx.AsyncClient(timeout=90.0) as client:
        for city, g in df.groupby("city"):
            lat = float(g["latitude"].iloc[0])
            lon = float(g["longitude"].iloc[0])
            c = await fetch_city_cams(client, city, lat, lon)
            parts.append(c)
            print(f"  CAMS {city}: {len(c)} h")
    return pd.concat(parts, ignore_index=True)


def prep(df):
    out = []
    for city, g in df.groupby("city"):
        g = g.sort_values("time").drop_duplicates("time").set_index("time")
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        g = g.reindex(full)
        g.index.name = "time"
        g["city"] = city
        for col in ("boundary_layer_height", "shortwave_radiation", "wind_direction",
                    "precipitation", "cloud_cover"):
            g[col] = g[col].interpolate(method="time", limit_direction="both")
            g[col] = g[col].fillna(g[col].median())
        wd = np.deg2rad(g["wind_direction"].to_numpy(dtype=float))
        g["wind_dir_sin"], g["wind_dir_cos"] = np.sin(wd), np.cos(wd)
        hour = g.index.hour.to_numpy(dtype=float)
        doy = g.index.dayofyear.to_numpy(dtype=float)
        g["hour_sin"], g["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
        g["doy_sin"], g["doy_cos"] = np.sin(2 * np.pi * doy / 366), np.cos(2 * np.pi * doy / 366)
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


WEATHER = [
    "temperature", "humidity", "wind_speed", "pressure", "wind_dir_sin", "wind_dir_cos",
    "precipitation", "cloud_cover", "boundary_layer_height", "shortwave_radiation",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
]
CAMS = ["cams_pm", "cams_pm10", "cams_no2"]


def evaluate(feats, data, name):
    t_max = data["time"].max()
    cutoff = t_max - pd.Timedelta(days=TEST_DAYS)
    gap = pd.Timedelta(days=GAP_DAYS)
    train = data.loc[data["time"] < cutoff - gap].dropna(subset=feats + ["target"])
    test = data.loc[data["time"] >= cutoff].dropna(subset=feats + ["target"])
    if len(train) < 500 or len(test) < 100:
        print(f"  {name}: za malo danych (train={len(train)}, test={len(test)})")
        return
    model = LGBMClassifier(
        n_estimators=614, learning_rate=0.0414, num_leaves=39, colsample_bytree=0.8766,
        subsample=0.8, subsample_freq=1, class_weight="balanced",
        n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
    )
    model.fit(train[feats], train["target"])
    pred = model.predict(test[feats])
    yt = test["target"].to_numpy()
    majority = (yt == int(np.bincount(train["target"], minlength=3).argmax())).mean()
    print(
        f"  {name:<34} acc={accuracy_score(yt, pred):.4f} bal={balanced_accuracy_score(yt, pred):.4f} "
        f"f1={f1_score(yt, pred, average='macro'):.4f} (train={len(train)}, majority={majority:.4f})"
    )
    print("   confusion:", confusion_matrix(yt, pred, labels=[0, 1, 2]).tolist())


async def main():
    t0 = time.perf_counter()
    base = pd.read_csv("/app/data/base_training.csv")
    base["time"] = pd.to_datetime(base["time"])
    cams = await fetch_all_cams(base)
    df = base.merge(cams, on=["city", "time"], how="left")
    df = prep(df)
    df["target"] = classify(df["pm2_5"])
    for c in sorted(df["city"].unique()):
        df[f"city_{c}"] = (df["city"] == c).astype(float)
    cities = [f"city_{c}" for c in sorted(df["city"].unique())]
    print(f"polaczone: {df.shape}, pokrycie CAMS: {df['cams_pm'].notna().mean():.2%} ({time.perf_counter()-t0:.0f}s)")

    evaluate(WEATHER + cities, df, "pogoda-only (referencja)")
    evaluate(CAMS + cities, df, "CAMS-only (prognoza emisji)")
    evaluate(WEATHER + CAMS + cities, df, "pogoda + CAMS")


asyncio.run(main())
