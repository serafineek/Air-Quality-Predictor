"""Rozszerza zbiór dobowy o SUROWE cechy sub-dobowe per (miasto, data) — dźwignie 1 i 6.

Z godzinowej bazy extended_training.csv (UTC+1, spójne z build_daily.py):
- pogoda: BLH popołudniowe max (wentylacja), BLH wieczorne (18-23, start emisji),
  amplituda BLH, wiatr wieczorny min, temp o 06, temp wieczorna, wilgotność nocna max,
  liczba godzin inwersji nocnej (BLH<200 i wiatr<2), godziny bezwietrza, SW max, opady 18-23;
- pomiar PM2.5: średnia nocna (22-05) / poranna (06-09) / wieczorna (18-23), max godzinowy.

Z godzinowego CAMS (cams_hourly.csv, gdy dostępny): CAMS w plasterkach noc/poranek/
popołudnie/wieczór, min/max/amplituda, udział nocy w dobie (kształt profilu epizodu).

Przesunięcia na dobę wystawienia I robi skrypt treningowy (jak add_path_features).
Zapis: /app/data/daily_dataset_ext3.csv
"""
import time

import numpy as np
import pandas as pd

BASE = "/app/data/extended_training.csv"
DAILY = "/app/data/daily_dataset_ext.csv"
CAMS_H = "/app/data/cams_hourly.csv"
OUT = "/app/data/daily_dataset_ext3.csv"
NIGHT = [22, 23, 0, 1, 2, 3, 4, 5]
MORNING = [6, 7, 8, 9]
AFTERNOON = [12, 13, 14, 15, 16, 17]
EVENING = [18, 19, 20, 21, 22, 23]


def weather_sub(base):
    b = base.copy()
    b["date"] = b["time"].dt.date
    hr = b["time"].dt.hour
    agg = b.groupby(["city", "date"]).agg(
        blh_max=("boundary_layer_height", "max"),
        sw_max=("shortwave_radiation", "max"),
        calm_hours=("wind_speed", lambda s: (s < 1.5).sum()),
        pm_max_hour=("pm2_5", "max"),
    ).reset_index()
    aft = b[hr.isin(AFTERNOON)].groupby(["city", "date"]).agg(
        blh_aft_max=("boundary_layer_height", "max"),
        temp_aft=("temperature", "mean"),
    ).reset_index()
    eve = b[hr.isin(EVENING)].groupby(["city", "date"]).agg(
        blh_eve=("boundary_layer_height", "mean"),
        wind_eve_min=("wind_speed", "min"),
        temp_eve=("temperature", "mean"),
        rain_eve=("precipitation", "sum"),
        pm_eve=("pm2_5", "mean"),
        no2_eve=("no2", "mean"),
        pm10_eve=("pm10", "mean"),
    ).reset_index()
    night = b[hr.isin(NIGHT)].groupby(["city", "date"]).agg(
        hum_night_max=("humidity", "max"),
        pm_night=("pm2_5", "mean"),
    ).reset_index()
    morn = b[hr.isin(MORNING)].groupby(["city", "date"]).agg(
        temp_06=("temperature", "first"),
        pm_morning=("pm2_5", "mean"),
        no2_morning=("no2", "mean"),
    ).reset_index()
    inv = b[hr.isin(NIGHT)].copy()
    inv["inv_hour"] = ((inv["boundary_layer_height"] < 200) & (inv["wind_speed"] < 2)).astype(int)
    inv = inv.groupby(["city", "date"])["inv_hour"].sum().reset_index()
    out = (agg.merge(aft, on=["city", "date"], how="left")
              .merge(eve, on=["city", "date"], how="left")
              .merge(night, on=["city", "date"], how="left")
              .merge(morn, on=["city", "date"], how="left")
              .merge(inv, on=["city", "date"], how="left"))
    out["date"] = pd.to_datetime(out["date"])
    return out


def cams_sub(path):
    c = pd.read_csv(path, parse_dates=["time"])
    c["date"] = c["time"].dt.date
    hr = c["time"].dt.hour
    agg = c.groupby(["city", "date"]).agg(
        cams_min=("cams_pm", "min"),
        cams_max=("cams_pm", "max"),
    ).reset_index()
    for name, hours in [("night", NIGHT), ("morning", MORNING),
                        ("aft", AFTERNOON), ("eve", EVENING)]:
        s = c[hr.isin(hours)].groupby(["city", "date"])["cams_pm"].mean().reset_index()
        agg = agg.merge(s, on=["city", "date"], how="left", suffixes=("", "_x"))
        agg = agg.rename(columns={"cams_pm": f"cams_{name}"})
    # NO2 w CAMS — znacznik emisji (szczyt poranny = transport, wieczorny = komunalna)
    for name, hours in [("night", NIGHT), ("morning", MORNING), ("eve", EVENING)]:
        s = c[hr.isin(hours)].groupby(["city", "date"])["cams_no2"].mean().reset_index()
        agg = agg.merge(s, on=["city", "date"], how="left")
        agg = agg.rename(columns={"cams_no2": f"cams_no2_{name}"})
    agg["cams_amp"] = agg["cams_max"] - agg["cams_min"]
    agg["date"] = pd.to_datetime(agg["date"])
    return agg


def main():
    t0 = time.perf_counter()
    daily = pd.read_csv(DAILY, parse_dates=["date"])
    base = pd.read_csv(BASE, parse_dates=["time"])
    ws = weather_sub(base)
    out = daily.merge(ws, on=["city", "date"], how="left")
    out["blh_amp"] = out["blh_max"] - out["blh_min"]
    try:
        cs = cams_sub(CAMS_H)
        out = out.merge(cs, on=["city", "date"], how="left")
        out["cams_night_share"] = out["cams_night"] / out["cams_pm"].clip(lower=1)
        print("CAMS godzinowy: OK", flush=True)
    except OSError:
        print("UWAGA: brak cams_hourly.csv — tylko cechy pogodowe", flush=True)
    out.to_csv(OUT, index=False)
    new_cols = [c for c in out.columns if c not in daily.columns]
    print(f"zbiór: {out.shape} ({time.perf_counter()-t0:.0f}s)")
    print("nowe kolumny:", new_cols)


if __name__ == "__main__":
    main()
