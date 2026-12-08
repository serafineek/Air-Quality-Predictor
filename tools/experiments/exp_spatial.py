"""Eksperyment 4: ostatnie dzwignie dla prognozy 'do przodu' z ISTNIEJACYCH danych.

Test na horyzoncie h=24 (prognoza 'jutro'), ten sam podzial chronologiczny (test 2024):
  V0: pogoda + wlasne lagi PM (referencja z exp1: 0.6953)
  V1: V0 + pomiary PM2.5 z POZOSTALYCH miast w chwili prognozy (adwekcja)
  V2: V0 + cisnienie znormalizowane per miasto (usuwa artefakt wysokosci n.p.m.)
  V3: V0 + adwekcja + cisnienie znormalizowane
Skalery/normalizacja tylko z danych treningowych.
"""
import os
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

RANDOM_STATE = 42
TEST_DAYS = 365
GAP_DAYS = 7
H = 24  # horyzont: jutro


def classify(v):
    return np.where(v <= 15, 0, np.where(v <= 35, 1, 2)).astype(int)


def load_prep(path):
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    out = {}
    for city, g in df.groupby("city"):
        g = g.sort_values("time").drop_duplicates("time").set_index("time")
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        g = g.reindex(full)
        g.index.name = "time"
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
        g["wind_mean_24h"] = g["wind_speed"].rolling(24, min_periods=1).mean()
        g["temp_mean_24h"] = g["temperature"].rolling(24, min_periods=1).mean()
        g["blh_mean_24h"] = g["boundary_layer_height"].rolling(24, min_periods=1).mean()
        out[city] = g
    return out


WEATHER = [
    "temperature", "humidity", "wind_speed", "pressure", "wind_dir_sin", "wind_dir_cos",
    "precipitation", "cloud_cover", "boundary_layer_height", "shortwave_radiation",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "wind_mean_24h", "temp_mean_24h", "blh_mean_24h",
]
OWN_PM = ["pm_lag1", "pm_mean_24", "pm_mean_48"]


def build(cities, spatial, norm_pressure, train_mask_fn):
    """Ramka (T x cechy) dla horyzontu H: pogoda@T, lagi PM z chwili T-H, opcjonalnie PM sasiadow."""
    pm_all = {c: g["pm2_5"] for c, g in cities.items()}
    # normalizacja cisnienia per miasto (statystyki tylko z treningu)
    p_stats = {}
    if norm_pressure:
        for c, g in cities.items():
            tr = train_mask_fn(g.index)
            p_stats[c] = (g.loc[tr, "pressure"].mean(), g.loc[tr, "pressure"].std() + 1e-6)

    frames = []
    for city, g in cities.items():
        n = len(g)
        feats = pd.DataFrame(index=g.index)
        for col in WEATHER:
            feats[col] = g[col]
        if norm_pressure:
            m, s = p_stats[city]
            feats["pressure"] = (g["pressure"] - m) / s
        pm = g["pm2_5"]
        feats["pm_lag1"] = pm.shift(H)
        feats["pm_mean_24"] = pm.shift(H).rolling(24, min_periods=1).mean()
        feats["pm_mean_48"] = pm.shift(H).rolling(48, min_periods=1).mean()
        if spatial:
            others = [c for c in cities if c != city]
            om = pd.concat([pm_all[c] for c in others], axis=1)
            feats["others_pm_mean"] = om.shift(H).mean(axis=1)
            feats["others_pm_max"] = om.shift(H).max(axis=1)
            # najblizszy 'sasiad emisyjny': Katowice/Krakow/Rzeszow (slaskie ogniwo) jako osobna cecha
            feats["others_pm_min"] = om.shift(H).min(axis=1)
        feats["target"] = classify(pm)
        feats["time"] = g.index
        feats["city"] = city
        frames.append(feats)
    return pd.concat(frames, ignore_index=True)


def evaluate(data, name, cutoff, gap):
    feats = [c for c in data.columns if c not in ("target", "time", "city")]
    train = data.loc[data["time"] < cutoff - gap].dropna()
    test = data.loc[data["time"] >= cutoff].dropna()
    model = LGBMClassifier(
        n_estimators=614, learning_rate=0.0414, num_leaves=39, colsample_bytree=0.8766,
        subsample=0.8, subsample_freq=1, class_weight="balanced",
        n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
    )
    model.fit(train[feats], train["target"])
    pred = model.predict(test[feats])
    yt = test["target"].to_numpy()
    majority = (yt == int(np.bincount(train["target"], minlength=3).argmax())).mean()
    cm = confusion_matrix(yt, pred, labels=[0, 1, 2])
    recall_haz = cm[2, 2] / cm[2].sum() if cm[2].sum() else 0
    print(
        f"  {name:<44} acc={accuracy_score(yt, pred):.4f} bal={balanced_accuracy_score(yt, pred):.4f} "
        f"f1={f1_score(yt, pred, average='macro'):.4f} rec.Nieb={recall_haz:.3f} (majority={majority:.4f})"
    )


def main():
    t0 = time.perf_counter()
    cities = load_prep(os.getenv("CSV_PATH", "/app/data/base_training.csv"))
    t_max = max(g.index.max() for g in cities.values())
    cutoff = t_max - pd.Timedelta(days=TEST_DAYS)
    gap = pd.Timedelta(days=GAP_DAYS)
    train_mask_fn = lambda idx: idx < cutoff - gap  # noqa: E731
    print(f"cutoff={cutoff.date()}, horyzont h={H} ({time.perf_counter()-t0:.0f}s)")

    variants = [
        ("V0 pogoda+wlasne lagi (ref.)", False, False),
        ("V1 + PM z innych miast (adwekcja)", True, False),
        ("V2 + cisnienie norm. per miasto", False, True),
        ("V3 + adwekcja + cisnienie norm.", True, True),
    ]
    for name, spatial, normp in variants:
        data = build(cities, spatial, normp, train_mask_fn)
        evaluate(data, name, cutoff, gap)


main()
