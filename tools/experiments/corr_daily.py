"""Macierz korelacji dla raportu: dobowe cechy vs dobowa średnia PM2.5 (okres treningowy).

Pearson + Spearman dla kluczowych zmiennych dobowych (pogoda, CAMS, historia, cykl dobowy).
Dane: daily_dataset_ext.csv, tylko wiersze z prawdą pomiarową, daty < 2024 (jak trening).
"""
import numpy as np
import pandas as pd

DATA = "/app/data/daily_dataset_ext.csv"

COLS = {
    "pm2_5": "PM2.5 (doba)",
    "cams_pm": "CAMS PM2.5",
    "cams_pm10": "CAMS PM10",
    "cams_no2": "CAMS NO2",
    "temp": "temperatura",
    "temp_night": "temp. nocą",
    "hum": "wilgotność",
    "wind": "wiatr",
    "wind_night_min": "wiatr nocą (min)",
    "pres": "ciśnienie",
    "rain": "opady (suma)",
    "cloud": "zachmurzenie",
    "blh": "BLH",
    "blh_night_min": "BLH nocą (min)",
    "sw": "promieniowanie (suma)",
    "inversion": "proxy inwersji",
    "no2_meas": "NO2 (pomiar)",
    "pm10_meas": "PM10 (pomiar)",
}


def main():
    daily = pd.read_csv(DATA, parse_dates=["date"])
    d = daily[(daily["date"] < "2024-01-01") & daily["pm2_5"].notna()].copy()
    print(f"wiersze treningowe: {len(d)}")
    cols = [c for c in COLS if c in d.columns]
    pear = d[cols].corr(method="pearson")["pm2_5"]
    spear = d[cols].corr(method="spearman")["pm2_5"]
    out = pd.DataFrame({"Pearson": pear, "Spearman": spear}).drop(index="pm2_5")
    out["|Pearson|"] = out["Pearson"].abs()
    out = out.sort_values("|Pearson|", ascending=False).drop(columns="|Pearson|")
    out.index = [COLS[c] for c in out.index]
    print(out.round(3).to_string())

    # pełna macierz dla najmocniejszych 8 zmiennych (do tabeli w raporcie)
    top = ["pm2_5"] + list(out.index[:7])
    inv = {v: k for k, v in COLS.items()}
    raw = ["pm2_5"] + [inv[i] for i in out.index[:7]]
    m = d[raw].corr(method="pearson").round(2)
    m.index = [COLS[c] for c in m.index]
    m.columns = [COLS[c] for c in m.columns]
    print("\nmacierz (top-8):")
    print(m.to_string())

    # ile klasa 2 da się "zobaczyć" z CAMS/pogody: korelacja z przekroczeniem progu
    d["haz"] = (d["pm2_5"] > 35).astype(int)
    for c in ("cams_pm", "blh_night_min", "wind_night_min", "inversion", "temp_night"):
        print(f"  punkt-biserialna(hazard, {COLS[c]}): "
              f"{d['haz'].corr(d[c]):.3f}")


if __name__ == "__main__":
    main()
