"""Dociąga GODZINOWE archiwum CAMS (PM2.5, PM10, NO2) dla 6 miast ze zbioru dobowego.

Potrzebne do cech sub-dobowych dnia D (noc/poranek/min/max, profil narastania epizodu)
— dźwignia 1 misji 85%. Strefa czasowa Etc/GMT-1, spójna z resztą pipeline'u.

Zapis: /app/data/cams_hourly.csv
Uruchomienie: docker exec -d airq2-backend sh -c "python /tmp/fetch_cams_hourly.py > /tmp/fetch_h.log 2>&1"
"""
import asyncio
import time

import httpx
import pandas as pd

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
DAILY = "/app/data/daily_dataset_ext.csv"
OUT = "/app/data/cams_hourly.csv"
FETCH_START = pd.Timestamp("2015-12-01").date()
VARS = "pm2_5,pm10,nitrogen_dioxide"


async def fetch_city(client, city, lat, lon, end):
    frames = []
    cursor = FETCH_START
    while cursor <= end:
        chunk_end = min(cursor + pd.Timedelta(days=364), end)
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": cursor.isoformat(), "end_date": chunk_end.isoformat(),
            "hourly": VARS, "timezone": "Etc/GMT-1",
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


async def main():
    t0 = time.perf_counter()
    daily = pd.read_csv(DAILY, parse_dates=["date"])
    parts = []
    async with httpx.AsyncClient(timeout=90.0) as client:
        for city, g in daily.groupby("city"):
            lat, lon = float(g["lat"].iloc[0]), float(g["lon"].iloc[0])
            end = g["date"].max().date()
            c = await fetch_city(client, city, lat, lon, end)
            parts.append(c)
            print(f"  {city}: {len(c)} godzin", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(OUT, index=False)
    print(f"zapisano {OUT}: {out.shape} ({time.perf_counter()-t0:.0f}s)")


asyncio.run(main())
