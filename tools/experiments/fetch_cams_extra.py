"""Dociąga dodatkowe zmienne CAMS (SO2, CO, AOD) — markery emisji spalania.

SO2 i CO w CAMS pochodzą z inwentarzy emisji (m.in. spalanie węgla w sezonie grzewczym)
i mogą nieść informację, której nie ma sama PM2.5 z CAMS.
Zapis: /app/data/cams_extra_daily.csv (dobowe średnie, miasta ze zbioru dobowego).

Uruchomienie: docker exec airq2-backend python /tmp/fetch_cams_extra.py
"""
import asyncio
import time

import httpx
import pandas as pd

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
DAILY = "/app/data/daily_dataset_ext.csv"
OUT = "/app/data/cams_extra_daily.csv"
FETCH_START = pd.Timestamp("2015-12-01").date()
VARS = "sulphur_dioxide,carbon_monoxide,aerosol_optical_depth"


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
                    "cams_so2": h.get("sulphur_dioxide"),
                    "cams_co": h.get("carbon_monoxide"),
                    "cams_aod": h.get("aerosol_optical_depth"),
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
            c["date"] = c["time"].dt.date
            d = c.groupby(["city", "date"]).agg(
                cams_so2=("cams_so2", "mean"),
                cams_co=("cams_co", "mean"),
                cams_aod=("cams_aod", "mean"),
            ).reset_index()
            parts.append(d)
            print(f"  {city}: {len(d)} dób", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out.to_csv(OUT, index=False)
    print(f"zapisano {OUT}: {out.shape} ({time.perf_counter()-t0:.0f}s)")


asyncio.run(main())
