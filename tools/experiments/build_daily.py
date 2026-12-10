"""Buduje dobowy zbiór uczący: prawda GIOŚ + pogoda ERA5 + CAMS, wszystko w ziarnie dnia.

Ziarno: (miasto, data). Prawda = dobowa średnia PM2.5 z pomiarów GIOŚ (min. 18 h danych).
Pogoda i CAMS agregowane do dób w TEJ SAMEJ ramie czasowej co base_training.csv
(stałe UTC+1, bez DST - tak zbudowano bazę). CAMS keszowany w /app/data/cams_daily.csv.

Uruchomienie: docker cp tools/experiments/build_daily.py airq2-backend:/tmp/
              docker exec airq2-backend python /tmp/build_daily.py
"""
import asyncio
import os
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
BASE = os.environ.get("BASE_CSV", "/app/data/extended_training.csv")
if not Path(BASE).exists():
    BASE = "/app/data/base_training.csv"
CAMS_CACHE = "/app/data/cams_daily_v2.csv"
OUT = os.environ.get("DAILY_OUT", "/app/data/daily_dataset_ext.csv")
FETCH_START = pd.Timestamp("2015-12-01").date()


def classify(v):
    return np.where(v <= 15, 0, np.where(v <= 35, 1, 2)).astype(int)


async def fetch_city_cams(client, city, lat, lon, end):
    frames = []
    cursor = FETCH_START
    while cursor <= end:
        chunk_end = min(cursor + pd.Timedelta(days=364), end)
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": cursor.isoformat(), "end_date": chunk_end.isoformat(),
            "hourly": "pm2_5,pm10,nitrogen_dioxide", "timezone": "Etc/GMT-1",
        }
        for attempt in range(6):
            try:
                r = await client.get(AIR_URL, params=params)
                if r.status_code == 429:
                    wait = 15 * (attempt + 1)
                    print(f"  429 przy {city} {cursor}, czekam {wait}s", flush=True)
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
            except httpx.HTTPError:
                if attempt == 5:
                    raise
                await asyncio.sleep(10 * (attempt + 1))
        await asyncio.sleep(1.5)
        cursor = chunk_end + pd.Timedelta(days=1)
    c = pd.concat(frames, ignore_index=True).drop_duplicates("time")
    c["city"] = city
    return c


def build_daily_truth(base):
    """Dobowe agregaty z godzinowej bazy (pomiary GIOŚ + pogoda ERA5).

    Oprócz średnich dobowych dokładamy cechy dobowego CYKLU - smog jest zjawiskiem
    nocno-poranńkowym (inwersja, niska BLH, sztorm wiatru), którego średnia dobowa nie widzi.
    """
    base = base.copy()
    # BLH z archiwum ma ~16% luk (era-zalezne!); interpolujemy krotkie serie przed agregacja,
    # zeby wzor brakow nie stawal sie szkodliwa cecha
    base = base.sort_values(["city", "time"])
    base["boundary_layer_height"] = base.groupby("city")["boundary_layer_height"].transform(
        lambda s: s.interpolate(method="linear", limit=6, limit_direction="both")
    )
    base["date"] = base["time"].dt.date
    wd = np.deg2rad(base["wind_direction"].to_numpy(dtype=float))
    base["w_sin"] = np.sin(wd) * base["wind_speed"]
    base["w_cos"] = np.cos(wd) * base["wind_speed"]
    night = base["time"].dt.hour.isin([22, 23, 0, 1, 2, 3, 4, 5])
    morning = base["time"].dt.hour.isin([6, 7, 8, 9])

    agg = base.groupby(["city", "date"]).agg(
        pm2_5=("pm2_5", "mean"),
        pm_hours=("pm2_5", "count"),
        no2_meas=("no2", "mean"),
        pm10_meas=("pm10", "mean"),
        temp=("temperature", "mean"),
        temp_min=("temperature", "min"),
        temp_max=("temperature", "max"),
        hum=("humidity", "mean"),
        hum_max=("humidity", "max"),
        wind=("wind_speed", "mean"),
        wind_max=("wind_speed", "max"),
        wind_min=("wind_speed", "min"),
        pres=("pressure", "mean"),
        rain=("precipitation", "sum"),
        rain_hours=("precipitation", lambda s: (s > 0.1).sum()),
        cloud=("cloud_cover", "mean"),
        blh=("boundary_layer_height", "mean"),
        blh_min=("boundary_layer_height", "min"),
        sw=("shortwave_radiation", "sum"),
        w_sin=("w_sin", "mean"),
        w_cos=("w_cos", "mean"),
        lat=("latitude", "first"),
        lon=("longitude", "first"),
    ).reset_index()

    n = base[night].groupby(["city", "date"]).agg(
        blh_night=("boundary_layer_height", "mean"),
        blh_night_min=("boundary_layer_height", "min"),
        wind_night=("wind_speed", "mean"),
        wind_night_min=("wind_speed", "min"),
        temp_night=("temperature", "mean"),
        hum_night=("humidity", "mean"),
    ).reset_index()
    m = base[morning].groupby(["city", "date"]).agg(
        blh_morning=("boundary_layer_height", "mean"),
        wind_morning=("wind_speed", "mean"),
    ).reset_index()
    agg = agg.merge(n, on=["city", "date"], how="left").merge(m, on=["city", "date"], how="left")
    # dni bez pelnych godzin nocnych/porannych: wstawiamy odpowiadajacy agregat dobowy
    for partial, full in [
        ("blh_night", "blh"), ("blh_night_min", "blh_min"), ("blh_morning", "blh"),
        ("wind_night", "wind"), ("wind_night_min", "wind_min"), ("wind_morning", "wind"),
        ("temp_night", "temp"), ("hum_night", "hum"),
    ]:
        agg[partial] = agg[partial].fillna(agg[full])
    for col in ("blh", "blh_min", "blh_night", "blh_night_min", "blh_morning"):
        agg[col] = agg[col].fillna(agg.groupby("city")[col].transform("median"))
    agg["temp_amp"] = agg["temp_max"] - agg["temp_min"]
    # proxy inwersji nocnej: niska BLH nocą przy bezwietrzu = korek + palenie
    agg["inversion"] = (1 / (1 + agg["blh_night_min"].clip(lower=1))) * (1 / (1 + agg["wind_night_min"]))
    agg["date"] = pd.to_datetime(agg["date"])
    # prawda tylko tam, gdzie doba pomiarowa jest kompletna
    agg.loc[agg["pm_hours"] < 18, "pm2_5"] = np.nan
    return agg


async def main():
    t0 = time.perf_counter()
    base = pd.read_csv(BASE, parse_dates=["time"])
    daily = build_daily_truth(base)
    end = daily["date"].max().date()

    try:
        cams_daily = pd.read_csv(CAMS_CACHE, parse_dates=["date"])
        print(f"CAMS z keszu: {cams_daily.shape}")
    except OSError:
        cams_daily = pd.DataFrame(columns=["city", "date", "cams_pm", "cams_pm10",
                                           "cams_no2", "cams_hours"])
    # kesz przyrostowy: dociagamy tylko miasta, ktorych w keszu brak
    cached_cities = set(cams_daily["city"].unique())
    parts = []
    async with httpx.AsyncClient(timeout=90.0) as client:
        for city, g in base.groupby("city"):
            if city in cached_cities:
                continue
            lat, lon = float(g["latitude"].iloc[0]), float(g["longitude"].iloc[0])
            city_end = g["time"].max().date()
            c = await fetch_city_cams(client, city, lat, lon, city_end)
            c["date"] = c["time"].dt.date
            d = c.groupby(["city", "date"]).agg(
                cams_pm=("cams_pm", "mean"),
                cams_pm10=("cams_pm10", "mean"),
                cams_no2=("cams_no2", "mean"),
                cams_hours=("cams_pm", "count"),
            ).reset_index()
            parts.append(d)
            print(f"  CAMS {city}: {len(d)} dób", flush=True)
    if parts:
        cams_daily = pd.concat([cams_daily] + parts, ignore_index=True)
        cams_daily["date"] = pd.to_datetime(cams_daily["date"])
        cams_daily = cams_daily.drop_duplicates(["city", "date"])
        cams_daily.to_csv(CAMS_CACHE, index=False)

    out = daily.merge(cams_daily.drop(columns=["cams_hours"], errors="ignore"),
                      on=["city", "date"], how="left")
    out = out.sort_values(["city", "date"]).reset_index(drop=True)
    out["target"] = classify(out["pm2_5"])
    out.to_csv(OUT, index=False)
    print(f"zbiór: {out.shape}, prawda pokryta: {out['pm2_5'].notna().mean():.2%}, "
          f"CAMS pokryty: {out['cams_pm'].notna().mean():.2%} ({time.perf_counter()-t0:.0f}s)")
    print("rozkład klas (dni z prawdą):", np.bincount(out.loc[out.pm2_5.notna(), "target"], minlength=3).tolist())
    for c, g in out.groupby("city"):
        print(f"  {c:<10} dni={g['pm2_5'].notna().sum():5d}  PM śr.={g['pm2_5'].mean():5.1f}  "
              f">35: {(g['pm2_5'] > 35).mean() * 100:.1f}%")


asyncio.run(main())
