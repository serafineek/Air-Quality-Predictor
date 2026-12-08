"""Eksperyment 1: przygotowanie danych + LightGBM na wszystkich scenariuszach.

Uruchomienie (w kontenerze backendu, gdzie jest Python i dane):
  docker cp tools/experiments/exp_gbm.py airq2-backend:/tmp/
  docker exec airq2-backend python /tmp/exp_gbm.py
Sciezke do CSV mozna zmienic zmienna srodowiskowa CSV_PATH
(domyślnie /app/data/base_training.csv).

Uczenie na base_training.csv (6 miast, GIOŚ 2022-2024). Podział chronologiczny
jak w aplikacji: test = ostatnie 365 dni, 7 dni przerwy. Bez losowego tasowania.

Scenariusze (jawnie podajemy, co jest przewidywane):
  S1 weather-only: klasa w godzinie T z pogody w T (jak główna metryka aplikacji, dni 3-10)
  S2 h=1:  klasa w T z pogody w T + historii PM2.5 do T-1 (prognoza 1h z pomiarami)
  S3 h=24: klasa w T z pogody w T + historii PM2.5 do T-24 (prognoza 'jutro')
Baselines: klasa większościowa, persystencja (klasa z T-h).
"""
import os
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

RANDOM_STATE = 42
TEST_DAYS = 365
GAP_DAYS = 7

CITY_COL = "city"


def load_prepared(path: str) -> pd.DataFrame:
    """Ciągła oś godzinowa per miasto; braki BLH/NO2/PM10 interpolowane; pm2_5 surowe."""
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    out = []
    for city, g in df.groupby(CITY_COL):
        g = g.sort_values("time").drop_duplicates("time").set_index("time")
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        g = g.reindex(full)
        g.index.name = "time"
        g[CITY_COL] = city
        for col in ("latitude", "longitude"):
            g[col] = g[col].ffill().bfill()
        # braki w zmiennych pomocniczych: interpolacja czasowa, potem mediana miasta
        for col in ("boundary_layer_height", "no2", "pm10", "shortwave_radiation",
                    "wind_direction", "precipitation", "cloud_cover"):
            g[col] = g[col].interpolate(method="time", limit_direction="both")
            g[col] = g[col].fillna(g[col].median())
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


def add_features(g: pd.DataFrame) -> pd.DataFrame:
    """Cechy liczone per miasto (jedna seria). g ma ciągłą oś godzinową."""
    g = g.copy()
    wd = np.deg2rad(g["wind_direction"].to_numpy(dtype=float))
    g["wind_dir_sin"], g["wind_dir_cos"] = np.sin(wd), np.cos(wd)
    hour = g["time"].dt.hour.to_numpy(dtype=float)
    doy = g["time"].dt.dayofyear.to_numpy(dtype=float)
    g["hour_sin"], g["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    g["doy_sin"], g["doy_cos"] = np.sin(2 * np.pi * doy / 366), np.cos(2 * np.pi * doy / 366)
    g["heating_season"] = g["time"].dt.month.isin([10, 11, 12, 1, 2, 3]).astype(float)

    pm = g["pm2_5"]
    # historia PM2.5 (znana w chwili prognozy; przesuwana o h względem celu)
    g["pm_lag1"] = pm.shift(1)
    g["pm_lag3"] = pm.shift(3)
    g["pm_lag6"] = pm.shift(6)
    g["pm_lag12"] = pm.shift(12)
    g["pm_lag24"] = pm.shift(24)
    g["pm_mean_6"] = pm.shift(1).rolling(6, min_periods=1).mean()
    g["pm_mean_12"] = pm.shift(1).rolling(12, min_periods=1).mean()
    g["pm_mean_24"] = pm.shift(1).rolling(24, min_periods=1).mean()
    g["pm_mean_48"] = pm.shift(1).rolling(48, min_periods=1).mean()
    g["pm_max_24"] = pm.shift(1).rolling(24, min_periods=1).max()
    g["pm_change_24"] = pm.shift(1) - pm.shift(25)
    g["no2_lag1"] = g["no2"].shift(1)
    g["pm10_lag1"] = g["pm10"].shift(1)

    g["wind_mean_24h"] = g["wind_speed"].rolling(24, min_periods=1).mean()
    g["temp_mean_24h"] = g["temperature"].rolling(24, min_periods=1).mean()
    g["pressure_change_24h"] = g["pressure"] - g["pressure"].shift(24)
    g["blh_mean_24h"] = g["boundary_layer_height"].rolling(24, min_periods=1).mean()
    return g


WEATHER_FEATS = [
    "temperature", "humidity", "wind_speed", "pressure", "wind_dir_sin", "wind_dir_cos",
    "precipitation", "cloud_cover", "boundary_layer_height", "shortwave_radiation",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos", "heating_season",
    "wind_mean_24h", "temp_mean_24h", "pressure_change_24h", "blh_mean_24h",
]
PM_FEATS = [
    "pm_lag1", "pm_lag3", "pm_lag6", "pm_lag12", "pm_lag24",
    "pm_mean_6", "pm_mean_12", "pm_mean_24", "pm_mean_48", "pm_max_24", "pm_change_24",
    "no2_lag1", "pm10_lag1",
]


def classify(v):
    return np.where(v <= 15, 0, np.where(v <= 35, 1, 2)).astype(int)


def report(name, y_true, y_pred, y_train):
    majority = int(np.bincount(y_train, minlength=3).argmax())
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    base = (y_true == majority).mean()
    print(f"  {name:<38} acc={acc:.4f} bal={bal:.4f} f1={f1:.4f} (majority={base:.4f})")
    return acc, bal, f1


def run_scenario(df, h, use_pm, lgbm_params):
    """h: horyzont (godziny od chwili ostatniego znanego pomiaru PM do celu)."""
    frames = []
    for city, g in df.groupby(CITY_COL):
        g = g.sort_values("time").reset_index(drop=True)
        # cechy PM przesuwamy o h-1 dodatkowych godzin (pm_lag1 liczone do T-1; dla h=24 do T-24)
        shift = h - 1
        for col in PM_FEATS:
            g[col + "_s"] = g[col].shift(shift)
        g["target"] = classify(g["pm2_5"])
        g["persist"] = classify(g["pm2_5"].shift(h))
        frames.append(g)
    data = pd.concat(frames, ignore_index=True)

    feats = WEATHER_FEATS + ([c + "_s" for c in PM_FEATS] if use_pm else [])
    cities = sorted(data[CITY_COL].unique())
    for c in cities:
        data[f"city_{c}"] = (data[CITY_COL] == c).astype(float)
    feats = feats + [f"city_{c}" for c in cities]

    t_max = data["time"].max()
    cutoff = t_max - pd.Timedelta(days=TEST_DAYS)
    gap = pd.Timedelta(days=GAP_DAYS)
    train_mask = data["time"] < cutoff - gap
    test_mask = data["time"] >= cutoff

    cols = feats + ["target"]
    train = data.loc[train_mask].dropna(subset=cols)
    test = data.loc[test_mask].dropna(subset=cols + ["persist"])
    Xtr, ytr = train[feats], train["target"].to_numpy()
    Xte, yte = test[feats], test["target"].to_numpy()

    label = f"h={h} {'pogoda+PM' if use_pm else 'pogoda-only'}"
    print(f"--- {label} | train={len(Xtr)} test={len(Xte)}")
    report("persystencja (klasa z T-h)", yte, test["persist"].to_numpy(), ytr)

    model = LGBMClassifier(
        **lgbm_params, subsample=0.8, subsample_freq=1, class_weight="balanced",
        n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
    )
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    report("LightGBM", yte, pred, ytr)
    print("  confusion:\n", confusion_matrix(yte, pred, labels=[0, 1, 2]))
    print(f"  fit: {time.perf_counter()-t0:.1f}s")

    # waznosc cech top 8
    imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
    print("  top cechy:", ", ".join(f"{n}" for n in imp.head(8).index))
    print()


def main():
    t0 = time.perf_counter()
    df = load_prepared(os.getenv("CSV_PATH", "/app/data/base_training.csv"))
    df = pd.concat([add_features(g) for _, g in df.groupby(CITY_COL)], ignore_index=True)
    print(f"dane: {df.shape}, przygotowanie {time.perf_counter()-t0:.1f}s")

    params = dict(n_estimators=614, learning_rate=0.0414, num_leaves=39, colsample_bytree=0.8766)
    run_scenario(df, h=1, use_pm=False, lgbm_params=params)   # S1: pogoda-only (jak aplikacja)
    run_scenario(df, h=1, use_pm=True, lgbm_params=params)    # S2: +1h z pomiarami
    run_scenario(df, h=24, use_pm=True, lgbm_params=params)   # S3: jutro


if __name__ == "__main__":
    main()
