#!/usr/bin/env python3
"""Buduje CSV do treningu w AirQ: pomiary PM2.5 ze stacji GIOS + pogoda z Open-Meteo.

Przyklady:
  pip install pandas openpyxl requests
  python build_training_csv.py --list 2023_PM25_1g.xlsx
  python build_training_csv.py --station MzWarAlNiepo --lat 52.22 --lon 21.01 \
      --out warszawa.csv 2022_PM25_1g.xlsx 2023_PM25_1g.xlsx 2024_PM25_1g.xlsx

Opcjonalnie dołóż NO2 i PM10 tej samej stacji (poprawiają prognozę na dziś i jutro):
  ... --no2 2022_NO2_1g.xlsx 2023_NO2_1g.xlsx --pm10 2022_PM10_1g.xlsx 2023_PM10_1g.xlsx
Pliki PM2.5 podaj przed opcjami --no2 i --pm10 (każda z nich bierze listę plików).
"""
import argparse
import sys
import time

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "surface_pressure",
          "wind_direction_10m", "precipitation", "cloud_cover", "boundary_layer_height",
          "shortwave_radiation"]
RENAME = {"temperature_2m": "temperature", "relative_humidity_2m": "humidity",
          "wind_speed_10m": "wind_speed", "surface_pressure": "pressure",
          "wind_direction_10m": "wind_direction", "cloud_cover": "cloud_cover",
          "precipitation": "precipitation", "boundary_layer_height": "boundary_layer_height",
          "shortwave_radiation": "shortwave_radiation"}


def read_sheet(path):
    return pd.read_excel(path, header=None, sheet_name=0)


def find_header_row(raw, station=None):
    """Zwraca (indeks wiersza z kodami stacji, indeks pierwszego wiersza z datami)."""
    first_data = None
    for i in range(len(raw)):
        if pd.notna(pd.to_datetime(raw.iat[i, 0], errors="coerce")) and not isinstance(raw.iat[i, 0], (int, float)):
            first_data = i
            break
    if first_data is None:
        raise ValueError("Nie znaleziono wierszy z datami w pierwszej kolumnie.")
    return first_data


def list_stations(path):
    raw = read_sheet(path)
    first_data = find_header_row(raw)
    print(f"Plik {path}: dane zaczynaja sie w wierszu {first_data + 1}")
    print("Wiersze naglowka (po kolei):")
    for i in range(first_data):
        print(f"  wiersz {i + 1}: " + " | ".join(str(v) for v in raw.iloc[i, :8].tolist()) + " ...")
    print("Kody stacji szukaj w wierszu o nazwie 'Kod stacji' (lub podobnej).")


def load_station(path, station):
    raw = read_sheet(path)
    first_data = find_header_row(raw)
    column = None
    for i in range(first_data):
        for j in range(1, raw.shape[1]):
            if str(raw.iat[i, j]).strip() == station:
                column = j
                break
        if column is not None:
            break
    if column is None:
        raise ValueError(f"W pliku {path} nie ma stacji {station}. Uruchom z --list, zeby zobaczyc naglowki.")
    body = raw.iloc[first_data:, [0, column]].copy()
    body.columns = ["time", "pm2_5"]
    body["time"] = pd.to_datetime(body["time"], errors="coerce")
    body["pm2_5"] = pd.to_numeric(body["pm2_5"].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    return body.dropna(subset=["time"])


def fetch_weather(lat, lon, start, end):
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "hourly": ",".join(HOURLY), "timezone": "Etc/GMT-1"}  # stale UTC+1, jak CET w GIOS
    for attempt in range(6):  # Open-Meteo bywa przeciazone (429) - czekamy i ponawiamy
        try:
            response = requests.get(ARCHIVE_URL, params=params, timeout=120)
            if response.status_code != 429:
                response.raise_for_status()
                break
        except requests.ConnectionError:
            pass
        time.sleep(20 * (attempt + 1))
    else:
        raise RuntimeError("Open-Meteo nie odpowiada. Sprobuj za kilka minut.")
    hourly = response.json()["hourly"]
    frame = pd.DataFrame(hourly)
    frame["time"] = pd.to_datetime(frame["time"])
    return frame.rename(columns=RENAME)


def build(pm, weather, shift_hours, extras=None):
    """extras: słownik {"no2": ramka(time, pm2_5), "pm10": ...} z dodatkowymi pomiarami tej stacji."""
    pm = pm.copy()
    pm["time"] = pm["time"] - pd.Timedelta(hours=shift_hours)
    pm = pm.drop_duplicates("time").sort_values("time")
    for name, frame in (extras or {}).items():
        extra = frame.copy()
        extra["time"] = extra["time"] - pd.Timedelta(hours=shift_hours)
        extra = extra.drop_duplicates("time").rename(columns={"pm2_5": name})
        pm = pm.merge(extra, on="time", how="left")
    merged = pm.merge(weather, on="time", how="inner").dropna(subset=["pm2_5", "temperature"])
    merged = merged[merged["pm2_5"] >= 0]
    return merged.reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="pliki .xlsx z archiwum GIOS (PM2.5, usrednianie 1-godzinne)")
    p.add_argument("--list", action="store_true", help="pokaz naglowki pierwszego pliku i zakoncz")
    p.add_argument("--station", help="kod stacji, np. MzWarAlNiepo")
    p.add_argument("--lat", type=float)
    p.add_argument("--lon", type=float)
    p.add_argument("--no2", nargs="*", default=[], help="pliki NO2 1g z archiwum GIOS (opcjonalnie)")
    p.add_argument("--pm10", nargs="*", default=[], help="pliki PM10 1g z archiwum GIOS (opcjonalnie)")
    p.add_argument("--out", default="train.csv")
    p.add_argument("--shift-hours", type=int, default=1,
                   help="o ile godzin cofnac znacznik czasu GIOS (domyslnie 1: GIOS podaje koniec godziny)")
    a = p.parse_args()
    if a.list:
        list_stations(a.files[0])
        return
    if not (a.station and a.lat is not None and a.lon is not None):
        sys.exit("Podaj --station, --lat i --lon (albo uzyj --list).")
    pm = pd.concat([load_station(f, a.station) for f in a.files])
    print(f"Pomiary PM2.5: {len(pm)} wierszy, brakow: {int(pm['pm2_5'].isna().sum())}")
    start, end = pm["time"].min().date(), pm["time"].max().date()
    print(f"Pobieram pogode z Open-Meteo {start} .. {end}")
    extras = {}
    for name, files in (("no2", a.no2), ("pm10", a.pm10)):
        if files:
            try:
                extras[name] = pd.concat([load_station(f, a.station) for f in files])
            except ValueError as exc:
                print(f"Pomijam {name}: {exc}")
    data = build(pm, fetch_weather(a.lat, a.lon, start, end), a.shift_hours, extras)
    data.to_csv(a.out, index=False, sep=",")
    print(f"Zapisano {a.out}: {len(data)} godzin. PM2.5 srednio {data['pm2_5'].mean():.1f} ug/m3")


if __name__ == "__main__":
    main()
