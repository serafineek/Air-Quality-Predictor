"""Short-term hourly nowcast ensemble for h = +1 h, +3 h, +6 h.

Trained on 2016-2024 hourly GIOŚ + ERA5 data (/app/data/extended_training.csv).
Strict chronological evaluation: train <= 2023-12-24 (7-day gap), clean test = 2024.
Only uses features available live from GIOŚ (last ~72h) + Open-Meteo hourly forecast.
Saves compact production bundle to /app/data/models/hourly_nowcast.joblib.
"""
import multiprocessing as mp
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.special import erf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

CSV_PATH = os.environ.get("HOURLY_CSV", "/app/data/extended_training.csv")
OUT_PATH = os.environ.get("HOURLY_OUT", "/app/data/models/hourly_nowcast.joblib")
HORIZONS = (1, 3, 6)
LOG15 = np.log1p(15.0)
LOG35 = np.log1p(35.0)

HOURLY_FEATS = [
    # Station history at issue time t0 = T - h
    "pm_t0", "pm_m1", "pm_m2", "pm_m3", "pm_m6", "pm_m12", "pm_m24", "pm_m48",
    "pm_diff_1h", "pm_diff_3h", "pm_diff_6h", "pm_diff_24h",
    "pm_ewm3", "pm_ewm6", "pm_mean6", "pm_mean12", "pm_mean24",
    "pm_std6", "pm_std24", "pm_max24", "pm_min24",
    "log_pm_t0", "log_pm_mean6", "log_pm_mean24",
    "pm_same_hr_yest", "pm_same_hr_2d",
    "no2_t0", "no2_diff_3h", "no2_mean6",
    "pm10_t0", "pm10_diff_3h", "pm10_mean6", "pm_pm10_ratio",
    # Weather at target hour T + changes from t0 -> T
    "temperature", "humidity", "wind_speed", "pressure",
    "wind_dir_sin", "wind_dir_cos", "precipitation", "cloud_cover",
    "boundary_layer_height", "shortwave_radiation",
    "temp_delta", "wind_delta", "blh_delta", "hum_delta", "pres_delta",
    "rain_path", "wind_path_mean", "blh_path_min",
    "wind_mean_24h", "temp_mean_24h", "blh_mean_24h", "pressure_change_24h",
    # Calendar & geo at T
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "is_weekend", "heating_season", "latitude", "longitude",
]


def classify(v):
    return np.where(v <= 15.0, 0, np.where(v <= 35.0, 1, 2)).astype(np.int32)


def norm_cdf(z):
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


def reg_to_proba(mu_log, sigma_log):
    p_le15 = norm_cdf((LOG15 - mu_log) / sigma_log)
    p_le35 = norm_cdf((LOG35 - mu_log) / sigma_log)
    out = np.clip(np.column_stack([
        np.clip(p_le15, 0.0, 1.0),
        np.clip(p_le35 - p_le15, 0.0, 1.0),
        np.clip(1.0 - p_le35, 0.0, 1.0),
    ]), 1e-6, 1.0)
    return out / out.sum(axis=1, keepdims=True)


def recency_weights(times, halflife_years=2.5):
    ref = times.max() + pd.Timedelta(hours=1)
    age_y = (ref - times).dt.total_seconds() / (365.25 * 86400.0)
    return (0.5 ** (age_y / halflife_years)).to_numpy(dtype=np.float32)


def load_hourly_grid():
    df = pd.read_csv(CSV_PATH)
    df["time"] = pd.to_datetime(df["time"])
    cities = []
    for city, g in df.groupby("city"):
        g = g.sort_values("time").drop_duplicates("time").set_index("time")
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        g = g.reindex(full)
        g.index.name = "time"
        g["city"] = city
        for col in ("latitude", "longitude"):
            g[col] = g[col].ffill().bfill()
        for col in ("temperature", "humidity", "wind_speed", "pressure", "wind_direction",
                    "precipitation", "cloud_cover", "boundary_layer_height", "shortwave_radiation"):
            if col in g.columns:
                g[col] = pd.to_numeric(g[col], errors="coerce").interpolate(method="time", limit=6)
        for col in ("pm2_5", "no2", "pm10"):
            if col in g.columns:
                g[col] = pd.to_numeric(g[col], errors="coerce")
        cities.append(g.reset_index())
    return cities


def build_horizon_frame(cities, h: int) -> pd.DataFrame:
    frames = []
    for g in cities:
        g = g.copy()
        t = g["time"]
        wd = np.deg2rad(g["wind_direction"].to_numpy(dtype=float))
        g["wind_dir_sin"], g["wind_dir_cos"] = np.sin(wd), np.cos(wd)
        hr = t.dt.hour.to_numpy(dtype=float)
        doy = t.dt.dayofyear.to_numpy(dtype=float)
        g["hour_sin"], g["hour_cos"] = np.sin(2 * np.pi * hr / 24.0), np.cos(2 * np.pi * hr / 24.0)
        g["doy_sin"], g["doy_cos"] = np.sin(2 * np.pi * doy / 366.0), np.cos(2 * np.pi * doy / 366.0)
        g["is_weekend"] = (t.dt.dayofweek >= 5).astype(np.float32)
        g["heating_season"] = t.dt.month.isin([10, 11, 12, 1, 2, 3]).astype(np.float32)

        # Weather rolling & deltas (t0 = T - h -> T)
        g["temp_delta"] = g["temperature"] - g["temperature"].shift(h)
        g["wind_delta"] = g["wind_speed"] - g["wind_speed"].shift(h)
        g["blh_delta"] = g["boundary_layer_height"] - g["boundary_layer_height"].shift(h)
        g["hum_delta"] = g["humidity"] - g["humidity"].shift(h)
        g["pres_delta"] = g["pressure"] - g["pressure"].shift(h)
        g["rain_path"] = g["precipitation"].rolling(h, min_periods=1).sum()
        g["wind_path_mean"] = g["wind_speed"].rolling(h, min_periods=1).mean()
        g["blh_path_min"] = g["boundary_layer_height"].rolling(h, min_periods=1).min()
        g["wind_mean_24h"] = g["wind_speed"].rolling(24, min_periods=6).mean()
        g["temp_mean_24h"] = g["temperature"].rolling(24, min_periods=6).mean()
        g["blh_mean_24h"] = g["boundary_layer_height"].rolling(24, min_periods=6).mean()
        g["pressure_change_24h"] = g["pressure"] - g["pressure"].shift(24)

        # Station history strictly up to t0 = T - h
        pm0 = g["pm2_5"].shift(h)
        g["pm_t0"] = pm0
        g["pm_m1"] = g["pm2_5"].shift(h + 1)
        g["pm_m2"] = g["pm2_5"].shift(h + 2)
        g["pm_m3"] = g["pm2_5"].shift(h + 3)
        g["pm_m6"] = g["pm2_5"].shift(h + 6)
        g["pm_m12"] = g["pm2_5"].shift(h + 12)
        g["pm_m24"] = g["pm2_5"].shift(h + 24)
        g["pm_m48"] = g["pm2_5"].shift(h + 48)
        g["pm_diff_1h"] = pm0 - g["pm_m1"]
        g["pm_diff_3h"] = pm0 - g["pm_m3"]
        g["pm_diff_6h"] = pm0 - g["pm_m6"]
        g["pm_diff_24h"] = pm0 - g["pm_m24"]
        g["pm_ewm3"] = pm0.ewm(halflife=3, min_periods=1).mean()
        g["pm_ewm6"] = pm0.ewm(halflife=6, min_periods=1).mean()
        g["pm_mean6"] = pm0.rolling(6, min_periods=2).mean()
        g["pm_mean12"] = pm0.rolling(12, min_periods=4).mean()
        g["pm_mean24"] = pm0.rolling(24, min_periods=6).mean()
        g["pm_std6"] = pm0.rolling(6, min_periods=2).std()
        g["pm_std24"] = pm0.rolling(24, min_periods=6).std()
        g["pm_max24"] = pm0.rolling(24, min_periods=6).max()
        g["pm_min24"] = pm0.rolling(24, min_periods=6).min()
        g["log_pm_t0"] = np.log1p(pm0.clip(lower=0))
        g["log_pm_mean6"] = np.log1p(g["pm_mean6"].clip(lower=0))
        g["log_pm_mean24"] = np.log1p(g["pm_mean24"].clip(lower=0))
        # Exact same hour of day yesterday / 2 days ago (always causal since h <= 6 < 24!)
        g["pm_same_hr_yest"] = g["pm2_5"].shift(24)
        g["pm_same_hr_2d"] = g["pm2_5"].shift(48)

        no2_0 = g["no2"].shift(h)
        pm10_0 = g["pm10"].shift(h)
        g["no2_t0"] = no2_0
        g["no2_diff_3h"] = no2_0 - g["no2"].shift(h + 3)
        g["no2_mean6"] = no2_0.rolling(6, min_periods=2).mean()
        g["pm10_t0"] = pm10_0
        g["pm10_diff_3h"] = pm10_0 - g["pm10"].shift(h + 3)
        g["pm10_mean6"] = pm10_0.rolling(6, min_periods=2).mean()
        g["pm_pm10_ratio"] = (pm0 / pm10_0.clip(lower=1.0)).clip(0.0, 2.0)

        # Keep ONLY valid rows where BOTH target pm2_5 and live measurement pm_t0 exist!
        valid = g["pm2_5"].notna() & g["pm_t0"].notna() & g["temperature"].notna()
        g = g.loc[valid, ["time", "city", "pm2_5"] + HOURLY_FEATS].copy()
        g["target"] = classify(g["pm2_5"].to_numpy())
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def fit_ensemble(tr_df, h):
    X = tr_df[HOURLY_FEATS].astype(np.float32)
    y = tr_df["target"].to_numpy(dtype=np.int32)
    y_log = np.log1p(tr_df["pm2_5"].clip(lower=0).to_numpy(dtype=np.float32))
    base_log = np.log1p(tr_df["pm_t0"].clip(lower=0).to_numpy(dtype=np.float32))
    y_resid = y_log - base_log
    w = recency_weights(tr_df["time"], halflife_years=2.5)

    # Estimate empirical residual sigma on chronological tail (last 15% of train)
    order = np.argsort(tr_df["time"].to_numpy())
    cut = int(len(order) * 0.85)
    i1, i2 = order[:cut], order[cut:]
    reg_kw = dict(
        n_estimators=500, learning_rate=0.03, num_leaves=31, max_depth=7, max_bin=127,
        min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=5.0, objective="huber",
        n_jobs=1, force_col_wise=True, random_state=42, verbose=-1,
    )
    m_sig = LGBMRegressor(**reg_kw).fit(X.iloc[i1], y_resid[i1])
    pred_sig = base_log[i2] + m_sig.predict(X.iloc[i2])
    sigma = float(np.clip(np.std(y_log[i2] - pred_sig), 0.08, 0.65))

    models = []
    # 1. LGBM Classifier
    models.append({
        "kind": "clf",
        "model": LGBMClassifier(
            n_estimators=550, learning_rate=0.03, num_leaves=31, max_depth=7, max_bin=127,
            min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=5.0, n_jobs=1, force_col_wise=True, random_state=42, verbose=-1,
        ).fit(X, y, sample_weight=w),
    })
    # 2. LGBM Residual log1p Regressor + calibrated Gaussian CDF
    models.append({
        "kind": "resid_reg",
        "sigma": sigma,
        "model": LGBMRegressor(**reg_kw).fit(X, y_resid, sample_weight=w),
    })
    # 3. XGBoost Classifier
    models.append({
        "kind": "clf",
        "model": XGBClassifier(
            n_estimators=500, learning_rate=0.03, max_depth=6, max_bin=128, min_child_weight=40,
            subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", n_jobs=1, random_state=42, eval_metric="mlogloss",
        ).fit(X, y, sample_weight=w),
    })
    # 4. HistGradientBoostingClassifier
    models.append({
        "kind": "clf",
        "model": HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.03, max_leaf_nodes=31, max_depth=7,
            min_samples_leaf=80, l2_regularization=5.0, random_state=42,
        ).fit(X, y, sample_weight=w),
    })
    return models, sigma


def predict_ensemble(models, X_df):
    base_log = np.log1p(np.clip(X_df["pm_t0"].to_numpy(dtype=np.float64), 0, None))
    ps = []
    for entry in models:
        if entry["kind"] == "clf":
            ps.append(entry["model"].predict_proba(X_df))
        elif entry["kind"] == "resid_reg":
            mu_log = base_log + entry["model"].predict(X_df)
            ps.append(reg_to_proba(mu_log, float(entry["sigma"])))
    p = np.mean(ps, axis=0)
    p = np.clip(p, 1e-6, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def run_one_horizon(h: int):
    t0 = time.perf_counter()
    cities = load_hourly_grid()
    df = build_horizon_frame(cities, h)
    tr = df[df["time"] <= "2023-12-24 23:00:00"].copy()
    te = df[(df["time"] >= "2024-01-01 00:00:00") & (df["time"] <= "2024-12-31 23:00:00")].copy()

    # 1. Honest 2024 holdout evaluation
    eval_models, sigma_eval = fit_ensemble(tr, h)
    X_te = te[HOURLY_FEATS].astype(np.float32)
    yt = te["target"].to_numpy()
    probs = predict_ensemble(eval_models, X_te)
    pred = probs.argmax(axis=1)
    pers = classify(te["pm_t0"].to_numpy())

    metrics = {
        "n_test": int(len(te)),
        "sigma": round(sigma_eval, 4),
        "persist_acc": round(float(accuracy_score(yt, pers)), 4),
        "persist_bal": round(float(balanced_accuracy_score(yt, pers)), 4),
        "persist_f1": round(float(f1_score(yt, pers, average="macro")), 4),
        "acc": round(float(accuracy_score(yt, pred)), 4),
        "bal": round(float(balanced_accuracy_score(yt, pred)), 4),
        "f1": round(float(f1_score(yt, pred, average="macro")), 4),
        "log_loss": round(float(log_loss(yt, probs, labels=[0, 1, 2])), 4),
        "bin_over_15": round(float(accuracy_score((yt >= 1).astype(int), (pred >= 1).astype(int))), 4),
        "cm": confusion_matrix(yt, pred, labels=[0, 1, 2]).tolist(),
    }

    # 2. Refit on full clean dataset through 2024-12-31 for live production
    prod_models, sigma_prod = fit_ensemble(df, h)
    medians = df[HOURLY_FEATS].median().fillna(0.0).to_dict()
    elapsed = time.perf_counter() - t0
    return h, metrics, prod_models, medians, elapsed


def main():
    t0 = time.perf_counter()
    print(f"Training hourly nowcast ensemble for horizons {HORIZONS}...", flush=True)
    models_by_h = {}
    metrics_by_h = {}
    medians_by_h = {}
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("spawn")) as pool:
        for h, m, prod_models, med, sec in pool.map(run_one_horizon, HORIZONS):
            models_by_h[h] = prod_models
            metrics_by_h[h] = m
            medians_by_h[h] = {k: float(v) for k, v in med.items()}
            print(
                f"  h=+{h}h ({sec:.0f}s): acc={m['acc']:.4f} (persist={m['persist_acc']:.4f}) "
                f"bal={m['bal']:.4f} f1={m['f1']:.4f} ll={m['log_loss']:.4f} bin(>15)={m['bin_over_15']:.4f} sigma={m['sigma']:.3f}",
                flush=True,
            )

    bundle = {
        "version": 1,
        "horizons": list(HORIZONS),
        "features": HOURLY_FEATS,
        "models": models_by_h,
        "medians": medians_by_h,
        "meta": {
            "protocol": "train<=2023-12-24 (luka 7 dni), czysty test 2024 (6 miast GIOŚ)",
            "metrics_2024": metrics_by_h,
        },
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    tmp = OUT_PATH + ".tmp"
    joblib.dump(bundle, tmp, compress=3)
    os.replace(tmp, OUT_PATH)
    print(f"Saved {OUT_PATH} ({os.path.getsize(OUT_PATH)/1e6:.1f} MB, total {time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
