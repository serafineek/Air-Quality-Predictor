"""Rozszerza zbiór uczący o lata 2018-2021: pomiary stacyjne z EEA (te same stacje GIOŚ,
raportowane do EEA jako zweryfikowane E1a) + pogoda ERA5 z Open-Meteo.

Dla każdego miasta wybierana jest JEDNA stacja PM2.5: kryterium ciągłości (średnia
2018-2021 najbliższa średniej stacji bazowej z 2022-2024) przy pokryciu >= 75%.
Wynik doklejany do schematu base_training.csv -> /app/data/extended_training.csv.
Pobrane zipy keszowane w /app/data/eea_cache.

Uruchomienie: docker exec airq2-backend python /tmp/extend_eea.py
"""
import time
import zipfile
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

EEA = "https://eeadmz1-downloads-api-appservice.azurewebsites.net"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
CACHE = Path("/app/data/eea_cache")
CACHE.mkdir(exist_ok=True)
BASE_CSV = "/app/data/base_training.csv"
OUT = "/app/data/extended_training.csv"
END = "2021-12-31T23:59:59Z"
# nazwy miast w słowniku EEA (bez polskich znaków dla Gdańska i Wrocławia)
EEA_NAME = {"Gdańsk": "Gdansk", "Wrocław": "Wroclaw"}
# miasta dotąd bez rozszerzenia dostają głębszy zakres (nowe joby); reszta idzie z keszu
CITY_START = {"Gdańsk": "2016-01-01T00:00:00Z", "Wrocław": "2016-01-01T00:00:00Z",
              "Rzeszów": "2016-01-01T00:00:00Z"}
DEFAULT_START = "2018-01-01T00:00:00Z"
POLLUTANTS = {  # kod EEA -> kolumna w bazie
    "6001": "pm2_5",
    "8": "no2",
    "5": "pm10",
}
HOURLY = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "surface_pressure",
          "wind_direction_10m", "precipitation", "cloud_cover", "boundary_layer_height",
          "shortwave_radiation"]
RENAME = {"temperature_2m": "temperature", "relative_humidity_2m": "humidity",
          "wind_speed_10m": "wind_speed", "surface_pressure": "pressure",
          "wind_direction_10m": "wind_direction", "cloud_cover": "cloud_cover",
          "precipitation": "precipitation", "boundary_layer_height": "boundary_layer_height",
          "shortwave_radiation": "shortwave_radiation"}


def download_city_pollutant(client, city, pcode, start):
    """Zip z parquetami (miasto, zanieczyszczenie, start-2021) -> dict stacja -> Series."""
    cache_zip = CACHE / f"{city}_{pcode}_{start[:4]}.zip"
    if cache_zip.exists() and cache_zip.stat().st_size > 1000:
        blob = cache_zip.read_bytes()
    else:
        body = {
            "countries": ["PL"], "cities": [EEA_NAME.get(city, city)],
            "pollutants": [f"http://dd.eionet.europa.eu/vocabulary/aq/pollutant/{pcode}"],
            "dataset": 2, "dateTimeStart": start, "dateTimeEnd": END,
            "aggregationType": "hour", "compress": True,
        }
        r = client.post(f"{EEA}/ParquetFile/async", json=body)
        if r.status_code != 200:
            print(f"  {city}/{pcode}: POST {r.status_code} {r.text[:120]}")
            return {}
        job_url = r.text.strip().strip('"')
        blob = None
        for _ in range(120):
            time.sleep(5)
            r = client.get(job_url)
            if r.status_code == 200:
                blob = r.content
                break
        if blob is None:
            print(f"  {city}/{pcode}: timeout")
            return {}
        cache_zip.write_bytes(blob)
    out = {}
    with zipfile.ZipFile(BytesIO(blob)) as z:
        for name in z.namelist():
            with z.open(name) as f:
                df = pd.read_parquet(f, columns=["Samplingpoint", "Start", "Value"])
            station = df["Samplingpoint"].iloc[0].split("/")[-1].split("_")[1]  # PL0140A
            s = pd.Series(df["Value"].to_numpy(dtype=float),
                          index=pd.to_datetime(df["Start"]))
            s = s[s >= 0].groupby(level=0).mean().sort_index()
            if station in out:  # kilka strumieni tej samej stacji -> scal
                out[station] = out[station].combine_first(s)
            else:
                out[station] = s
    return out


def pick_station(series_by_station, base_mean, start):
    """Stacja z seria >= 2 lata, pokryciem WLASNEGO zakresu >= 75%,
    o średniej najbliżej średniej stacji bazowej (kryterium ciągłości)."""
    best, best_diff = None, np.inf
    for code, s in series_by_station.items():
        if len(s) < 2 * 365.25 * 24:
            continue
        span_h = max((s.index.max() - s.index.min()).total_seconds() / 3600, 1)
        if len(s) / span_h < 0.75:
            continue
        diff = abs(s.mean() - base_mean)
        if diff < best_diff:
            best, best_diff = code, diff
    return best


def fetch_weather(lat, lon, start, end):
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "hourly": ",".join(HOURLY), "timezone": "Etc/GMT-1"}
    for attempt in range(6):
        try:
            r = httpx.get(ARCHIVE_URL, params=params, timeout=180)
            if r.status_code != 429:
                r.raise_for_status()
                break
        except httpx.HTTPError:
            pass
        time.sleep(20 * (attempt + 1))
    else:
        raise RuntimeError("Open-Meteo nie odpowiada")
    h = r.json()["hourly"]
    frame = pd.DataFrame(h)
    frame["time"] = pd.to_datetime(frame["time"])
    return frame.rename(columns=RENAME)


def main():
    t0 = time.perf_counter()
    base = pd.read_csv(BASE_CSV, parse_dates=["time"])
    parts = []
    with httpx.Client(timeout=180, follow_redirects=True) as client:
        for city, g in base.groupby("city"):
            lat, lon = float(g["latitude"].iloc[0]), float(g["longitude"].iloc[0])
            base_mean = float(g["pm2_5"].mean())
            start = CITY_START.get(city, DEFAULT_START)
            per_pollutant = {}
            for pcode, col in POLLUTANTS.items():
                stations = download_city_pollutant(client, city, pcode, start)
                print(f"  {city}/{col}: stacje={[(k, len(v)) for k, v in stations.items()]}",
                      flush=True)
                per_pollutant[col] = stations
            pm_stations = per_pollutant["pm2_5"]
            chosen = pick_station(pm_stations, base_mean, start)
            if chosen is None and pm_stations:  # awaryjnie: dowolna seria >= 1.5 roku
                cands = {k: v for k, v in pm_stations.items() if len(v) >= 1.5 * 365.25 * 24}
                if cands:
                    chosen = min(cands, key=lambda k: abs(cands[k].mean() - base_mean))
                    print(f"  !! {city}: stacja awaryjna {chosen}")
            if chosen is None:
                print(f"  !! {city}: brak stacji PM2.5 z pokryciem, pomijam")
                continue
            frame = pd.DataFrame({"time": pm_stations[chosen].index,
                                  "pm2_5": pm_stations[chosen].to_numpy()})
            for col in ("no2", "pm10"):
                # preferujemy tę samą stację; jak nie mierzy, bierzemy najdłuższą serie
                stations = per_pollutant[col]
                s = stations.get(chosen)
                if s is None and stations:
                    s = max(stations.values(), key=len)
                if s is not None:
                    frame = frame.merge(pd.DataFrame({"time": s.index, col: s.to_numpy()}),
                                        on="time", how="left")
            weather = fetch_weather(lat, lon, frame["time"].min().date().isoformat(),
                                    frame["time"].max().date().isoformat())
            merged = frame.merge(weather, on="time", how="inner")
            merged["city"] = city
            merged["latitude"], merged["longitude"] = lat, lon
            merged = merged[merged["pm2_5"] >= 0]
            parts.append(merged)
            print(f"  {city}: stacja {chosen}, {len(merged)} h, "
                  f"PM śr. {merged['pm2_5'].mean():.1f} (baza {base_mean:.1f})", flush=True)

    ext = pd.concat(parts, ignore_index=True)
    cols = list(base.columns)
    for c in cols:
        if c not in ext:
            ext[c] = np.nan
    combined = pd.concat([base, ext[cols]], ignore_index=True)
    combined = combined.drop_duplicates(["city", "time"]).sort_values(["city", "time"])
    combined.to_csv(OUT, index=False)
    print(f"\nzapisano {OUT}: {combined.shape} ({time.perf_counter()-t0:.0f}s)")
    for c, g in combined.groupby("city"):
        print(f"  {c:<10} {g['time'].min()} .. {g['time'].max()}  h={len(g)}")


if __name__ == "__main__":
    main()
