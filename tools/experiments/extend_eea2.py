"""Rozszerzenie #2: 10 dodatkowych miast (2016-2021) z EEA + ERA5 -> extended_training_v2.csv.

Dodatkowe miasta sluza WYLACZNIE treningowi (wiecej wierszy, lepsze cechy przestrzenne);
test pozostaje na 6 miastach produkcyjnych w 2024.
Wybor stacji dla nowych miast: najdluzsza seria z pokryciem wlasnego zakresu >= 75%
(nie ma stacji bazowej do kryterium ciaglosci).

Uruchomienie: docker exec airq2-backend python /tmp/extend_eea2.py
"""
import sys
import time

import numpy as np
import pandas as pd
import httpx

sys.path.insert(0, "/tmp")
from extend_eea import download_city_pollutant, fetch_weather

IN_CSV = "/app/data/extended_training.csv"
OUT = "/app/data/extended_training_v2.csv"
START = "2016-01-01T00:00:00Z"

NEW_CITIES = [  # (nazwa_w_zbiorze, nazwa_EEA, lat, lon)
    ("Poznań", "Poznan", 52.4064, 16.9252),
    ("Łódź", "Lódz", 51.7592, 19.4560),
    ("Szczecin", "Szczecin", 53.4285, 14.5528),
    ("Lublin", "Lublin", 51.2465, 22.5684),
    ("Białystok", "Bialystok", 53.1325, 23.1688),
    ("Opole", "Opole", 50.6751, 17.9213),
    ("Kielce", "Kielce", 50.8661, 20.6286),
    ("Toruń", "Torun", 53.0138, 18.5984),
    ("Olsztyn", "Olsztyn", 53.7784, 20.4801),
    ("Zielona Góra", "Zielona Góra", 51.9356, 15.5062),
]
POLLUTANTS = {"6001": "pm2_5", "8": "no2", "5": "pm10"}


def pick_station_new(series_by_station):
    """Najdluzsza seria z pokryciem wlasnego zakresu >= 75% i >= 2 latami danych."""
    best, best_len = None, 0
    for code, s in series_by_station.items():
        if len(s) < 2 * 365.25 * 24:
            continue
        span_h = max((s.index.max() - s.index.min()).total_seconds() / 3600, 1)
        if len(s) / span_h < 0.75:
            continue
        if len(s) > best_len:
            best, best_len = code, len(s)
    return best


def main():
    t0 = time.perf_counter()
    base = pd.read_csv(IN_CSV, parse_dates=["time"])
    parts = []
    with httpx.Client(timeout=180, follow_redirects=True) as client:
        for name, eea_name, lat, lon in NEW_CITIES:
            per_pollutant = {}
            for pcode, col in POLLUTANTS.items():
                stations = download_city_pollutant(client, eea_name, pcode, START)
                print(f"  {name}/{col}: stacje={[(k, len(v)) for k, v in stations.items()]}",
                      flush=True)
                per_pollutant[col] = stations
            pm_stations = per_pollutant["pm2_5"]
            chosen = pick_station_new(pm_stations)
            if chosen is None and pm_stations:
                chosen = max(pm_stations, key=lambda k: len(pm_stations[k]))
                print(f"  !! {name}: stacja awaryjna {chosen}")
            if chosen is None:
                print(f"  !! {name}: brak danych PM2.5, pomijam", flush=True)
                continue
            frame = pd.DataFrame({"time": pm_stations[chosen].index,
                                  "pm2_5": pm_stations[chosen].to_numpy()})
            for col in ("no2", "pm10"):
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
            merged["city"] = name
            merged["latitude"], merged["longitude"] = lat, lon
            merged = merged[merged["pm2_5"] >= 0]
            parts.append(merged)
            print(f"  {name}: stacja {chosen}, {len(merged)} h, "
                  f"PM śr. {merged['pm2_5'].mean():.1f}", flush=True)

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
        print(f"  {c:<14} {g['time'].min()} .. {g['time'].max()}  h={len(g)}")


if __name__ == "__main__":
    main()
