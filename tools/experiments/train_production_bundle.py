"""Pakiet produkcyjny v2 — dwugałęziowy zespół dobowy (Adaptive-CAMS + Weather/GIOŚ).

Ulepszenia względem v1:
- Usunięcie 1777 zepsutych wierszy (NaN pm_target -> klasa 2) w zbiorze uczącym i testowym.
- Dwie niezależne gałęzie fizyczne łączone geometrycznie (55% Adaptive-CAMS + 45% Weather+GIOŚ):
  * Gałąź AC: adaptacyjny debiasing CAMS (rolling 21d + EWM 5d/10d) + szum CAMS w treningu
    (domain randomization pod operacyjny CAMS) + LightGBM/XGBoost/HistGB/Ordinal/log1p-CDF.
  * Gałąź WG: czysta pogoda ERA5 + historia stacji GIOŚ (odporna na dryf/awarię CAMS).
- Dwuskalowe ważenie recencyjne (hl=1.5 i hl=3.0 lat) + aktualna klimatologia (>=2021).
- Silna regularyzacja (L1/L2, max_depth=5-6, num_leaves=23) — ~15x mniejszy plik niż v1 (395 MB)
  oraz blisko 3x lepsza kalibracja (log_loss ~0.42 vs 1.24).

Najpierw wykonuje uczciwą ewaluację (train <= 2023-12-24, luka 7 dni, test = czysty 2024),
a potem doucza ten sam przepis na pełnym czystym zakresie do końca 2024 i zapisuje pakiet.
"""
import multiprocessing as mp
import os
import sys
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
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")
sys.path.insert(0, "/tmp")
from train_daily2 import add_debias, build_rows
from train_daily3 import add_anomalies, add_episode_features, recency_weights
from train_daily5 import add_path_features
from train_daily8 import add_subdaily
from train_daily8c import add_v6
from train_daily12 import add_no2sub

DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext3.csv")
OUT = os.environ.get("OUT_BUNDLE", "/app/data/models/daily_ensemble.joblib")
HORIZONS = (1, 2, 3, 4, 5)
LOG15 = np.log1p(15.0)
LOG35 = np.log1p(35.0)
BLEND_W_AC = 0.55

WG_FEATS = [
    "w_temp", "w_temp_min", "w_temp_max", "w_temp_amp", "w_hum", "w_hum_max",
    "w_wind", "w_wind_max", "w_wind_min", "w_pres", "w_rain", "w_rain_hours",
    "w_cloud", "w_blh", "w_blh_min", "w_sw", "w_blh_night", "w_blh_night_min",
    "w_wind_night", "w_wind_night_min", "w_temp_night", "w_hum_night",
    "w_blh_morning", "w_wind_morning", "w_inversion", "w_sin", "w_cos",
    "w_prev_blh_night_min", "w_prev_wind_night_min", "w_prev_rain", "w_prev_inversion",
    "temp_eve", "rain_eve", "hum_night_max", "temp_06", "sw_max", "temp_aft", "wind_eve_min",
    "dow", "is_weekend", "month", "heating_season", "hdd", "hdd_night",
    "doy_sin", "doy_cos", "holiday", "ferie", "lat", "lon", "city_code",
    "pm_i0", "pm_i1", "pm_i2", "pm_i3", "pm_mean3", "pm_mean7", "pm_mean14", "pm_mean21",
    "pm_std14", "pm_ewm10", "pm_trend7", "pm_max3_i0", "pm_haz5_i0", "dry_days_i0",
    "no2_i0", "pm10_i0", "pm_night_i0", "pm_morning_i0", "pm_eve_i0", "pm_max_i0",
    "no2_eve_i0", "no2_morning_i0", "pm10_eve_i0", "pm_anom_i0",
    "log_pm_i0", "log_pm_mean3", "log_pm_mean7", "stagnation_idx",
]

ADAPT_CAMS_FEATS = [
    "c_pm_mult21", "c_pm_mult_ewm", "c_pm_mult_ewm5",
    "c_pm_add21", "c_pm_add_ewm", "c_pm_add_ewm5", "c_pm_blend",
    "c_log_pm_mult", "c_log_pm_blend", "c_log_pm_ewm5",
    "adj_cams_night", "adj_cams_morning", "adj_cams_aft", "adj_cams_eve",
    "adj_cams_min", "adj_cams_max", "adj_cams_dm1", "adj_cams_dm2",
    "adj_cams_pm10", "adj_oth_cams_d",
    "adj_cams_no2", "adj_cams_no2_night", "adj_cams_no2_morning", "adj_cams_no2_eve",
    "adj_cams_slope1", "adj_cams_trend", "adj_cams_gap_d", "adj_cams_amp",
    "adj_cams_wind", "adj_cams_blh",
    "cams_night_share", "cams_ratio",
]

AC_FEATS = WG_FEATS + ADAPT_CAMS_FEATS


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


def eval_member(entry, X):
    kind = entry["kind"]
    if kind == "clf":
        return entry["model"].predict_proba(X)
    if kind == "ord":
        p1 = entry["m1"].predict_proba(X)[:, 1]
        p2 = np.minimum(entry["m2"].predict_proba(X)[:, 1], p1)
        out = np.clip(np.column_stack([1.0 - p1, p1 - p2, p2]), 1e-6, 1.0)
        return out / out.sum(axis=1, keepdims=True)
    if kind == "reg":
        return reg_to_proba(entry["model"].predict(X), float(entry["sigma"]))
    raise ValueError(kind)


def inject_cams_noise(X_df, cols_to_noise, h, seed, copies=2):
    rng = np.random.default_rng(seed)
    idx = [X_df.columns.get_loc(c) for c in cols_to_noise if c in X_df.columns]
    base = X_df.to_numpy(dtype=np.float32)
    out = [base]
    sigma = 0.16 + 0.03 * h
    for _ in range(copies):
        noisy = base.copy()
        mult = np.exp(rng.normal(0.0, sigma, size=(len(base), 1))).astype(np.float32)
        add = rng.normal(0.0, 1.5 + 0.4 * h, size=(len(base), 1)).astype(np.float32)
        for j in idx:
            cname = X_df.columns[j]
            if cname.startswith("c_log_"):
                noisy[:, j] = np.clip(noisy[:, j] + np.log(mult[:, 0]), 0, None)
            elif "trend" in cname or "slope" in cname or "gap" in cname:
                noisy[:, j] = noisy[:, j] * mult[:, 0] + add[:, 0]
            else:
                noisy[:, j] = np.clip(noisy[:, j] * mult[:, 0] + 0.5 * add[:, 0], 0, None)
        out.append(noisy)
    return np.vstack(out)


def prepare_dataset(daily):
    cache = "/tmp/static_base_v1.pkl"
    if os.path.exists(cache):
        df = joblib.load(cache)
    else:
        df = build_rows(daily).reset_index(drop=True)
        df = add_episode_features(df, daily)
        df["cams_trend"] = df["cams_pm"] - df["cams_i0"]
        df = add_path_features(df, daily)
        df["cams_gap_d"] = df["cams_pm"] - df["oth_cams_d"]
        df = add_subdaily(df, daily)
        df = add_v6(df, daily)
        df = add_no2sub(df, daily)
        df["log_pm_i0"] = np.log1p(df["pm_i0"].clip(lower=0))
        df["log_pm_mean3"] = np.log1p(df["pm_mean3"].clip(lower=0))
        df["log_pm_mean7"] = np.log1p(df["pm_mean7"].clip(lower=0))
        df["stagnation_idx"] = df["hdd_night"] / (
            (df["w_wind_night"].clip(lower=0) + 1.0)
            * (df["w_blh_night"].clip(lower=30) / 100.0)
        )
        df["city_code"] = df["city"].astype("category").cat.codes.astype(float)

    # Causal rolling adaptive CAMS & recent PM features on issue day I
    frames = []
    for city, g in daily.groupby("city"):
        g = g.sort_values("date").drop_duplicates("date").set_index("date")
        full = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full)
        pm, cams = g["pm2_5"], g["cams_pm"]
        err = cams - pm
        ratio = (pm / cams.clip(lower=1.0)).clip(0.2, 4.0)
        no2_ratio = (g["no2_meas"] / g["cams_no2"].clip(lower=1.0)).clip(0.2, 4.0)
        frames.append(pd.DataFrame({
            "city": city,
            "issue_date": g.index,
            "cams_bias_7d": err.rolling(7, min_periods=3).mean().to_numpy(),
            "cams_bias_14d": err.rolling(14, min_periods=5).mean().to_numpy(),
            "cams_bias_21d": err.rolling(21, min_periods=7).mean().to_numpy(),
            "cams_ratio_7d": ratio.rolling(7, min_periods=3).median().to_numpy(),
            "cams_ratio_14d": ratio.rolling(14, min_periods=5).median().to_numpy(),
            "cams_ratio_21d": ratio.rolling(21, min_periods=7).median().to_numpy(),
            "cams_ratio_ewm": ratio.ewm(halflife=10, min_periods=3).mean().to_numpy(),
            "cams_bias_ewm": err.ewm(halflife=10, min_periods=3).mean().to_numpy(),
            "cams_ratio_ewm5": ratio.ewm(halflife=5, min_periods=2).mean().to_numpy(),
            "cams_bias_ewm5": err.ewm(halflife=5, min_periods=2).mean().to_numpy(),
            "cams_no2_ratio_21d": no2_ratio.rolling(21, min_periods=5).median().to_numpy(),
            "pm_mean21": pm.rolling(21, min_periods=7).mean().to_numpy(),
            "pm_std14": pm.rolling(14, min_periods=5).std().to_numpy(),
            "pm_ewm10": pm.ewm(halflife=10, min_periods=3).mean().to_numpy(),
        }))
    adapt = pd.concat(frames, ignore_index=True)
    df = df.copy()
    df["issue_date"] = df["date"] - pd.to_timedelta(df["h"], unit="D")
    df = df.merge(adapt, on=["city", "issue_date"], how="left")

    r21 = df["cams_ratio_21d"].fillna(df["cams_ratio_14d"]).fillna(df["cams_ratio_7d"]).fillna(1.0)
    r_ewm = df["cams_ratio_ewm"].fillna(r21).fillna(1.0)
    r5 = df["cams_ratio_ewm5"].fillna(r21).fillna(1.0)
    b21 = df["cams_bias_21d"].fillna(df["cams_bias_14d"]).fillna(df["cams_bias_7d"]).fillna(0.0)
    b_ewm = df["cams_bias_ewm"].fillna(b21).fillna(0.0)
    b5 = df["cams_bias_ewm5"].fillna(b21).fillna(0.0)
    nr21 = df["cams_no2_ratio_21d"].fillna(1.0)

    df["c_pm_mult21"] = df["cams_pm"] * r21
    df["c_pm_mult_ewm"] = df["cams_pm"] * r_ewm
    df["c_pm_mult_ewm5"] = df["cams_pm"] * r5
    df["c_pm_add21"] = (df["cams_pm"] - b21).clip(lower=0)
    df["c_pm_add_ewm"] = (df["cams_pm"] - b_ewm).clip(lower=0)
    df["c_pm_add_ewm5"] = (df["cams_pm"] - b5).clip(lower=0)
    df["c_pm_blend"] = 0.6 * df["c_pm_mult21"] + 0.4 * df["c_pm_add21"]
    df["c_log_pm_mult"] = np.log1p(df["c_pm_mult21"].clip(lower=0))
    df["c_log_pm_blend"] = np.log1p(df["c_pm_blend"].clip(lower=0))
    df["c_log_pm_ewm5"] = np.log1p(df["c_pm_mult_ewm5"].clip(lower=0))

    for col in ("cams_night", "cams_morning", "cams_aft", "cams_eve", "cams_min", "cams_max",
                "cams_dm1", "cams_dm2", "cams_pm10", "oth_cams_d"):
        if col in df.columns:
            df[f"adj_{col}"] = df[col] * r21
    for col in ("cams_no2", "cams_no2_night", "cams_no2_morning", "cams_no2_eve"):
        if col in df.columns:
            df[f"adj_{col}"] = df[col] * nr21

    df["adj_cams_slope1"] = df["c_pm_mult21"] - df["adj_cams_dm1"]
    df["adj_cams_trend"] = df["c_pm_mult21"] - df["pm_i0"]
    df["adj_cams_gap_d"] = df["c_pm_mult21"] - df["adj_oth_cams_d"]
    df["adj_cams_amp"] = df["adj_cams_max"] - df["adj_cams_min"]
    df["adj_cams_wind"] = df["c_pm_mult21"] / (df["w_wind"].clip(lower=0) + 1.5)
    df["adj_cams_blh"] = df["c_pm_mult21"] / (df["w_blh_night_min"].clip(lower=20) / 100.0)

    # CRITICAL: drop missing-target rows so NaN is never mislabeled as class 2!
    df = df[df["pm_target"].notna()].reset_index(drop=True)
    # Deterministic sorted city_code mapping for production consistency
    cities_sorted = sorted(df["city"].unique())
    city_codes = {c: float(i) for i, c in enumerate(cities_sorted)}
    df["city_code"] = df["city"].map(city_codes).astype(float)
    return df, city_codes


def fit_horizon_bundle(args):
    """Train both AC and WG dual-recency multi-family branches for horizon h."""
    h, tr_df = args
    y_tr = tr_df["target"].to_numpy(dtype=np.int32)
    pm_tr = tr_df["pm_target"].to_numpy(dtype=np.float32)
    d_tr = tr_df["date"].reset_index(drop=True)
    ref = d_tr.max() + pd.Timedelta(days=1)

    cams_noise_cols = [c for c in AC_FEATS if c.startswith(("c_", "adj_cams", "cams_"))]
    X_wg_df = tr_df[WG_FEATS].astype(np.float32)
    X_ac_df = tr_df[AC_FEATS].astype(np.float32)

    sigma_ac = 0.36 + 0.025 * h
    sigma_wg = 0.42 + 0.035 * h

    models_ac = []
    models_wg = []

    # Dual-recency (hl=1.5 adapts to recent emission policy, hl=3.0 preserves rare extreme episodes)
    for hl, seed in ((1.5, 42), (3.0, 2024)):
        w_base = recency_weights(d_tr, hl, ref=ref).to_numpy()

        # ---- Branch WG (Weather + GIOŚ, zero CAMS) ----
        lgb_wg_kw = dict(
            n_estimators=500, learning_rate=0.025, num_leaves=23, max_depth=6, max_bin=127,
            min_child_samples=70, subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=1.5, reg_lambda=8.0, n_jobs=1, force_col_wise=True, random_state=seed, verbose=-1,
        )
        models_wg.append({"kind": "clf", "model": LGBMClassifier(**lgb_wg_kw).fit(X_wg_df, y_tr, sample_weight=w_base)})
        m1 = LGBMClassifier(**lgb_wg_kw).fit(X_wg_df, (y_tr >= 1).astype(int), sample_weight=w_base)
        m2 = LGBMClassifier(**lgb_wg_kw).fit(X_wg_df, (y_tr >= 2).astype(int), sample_weight=w_base)
        models_wg.append({"kind": "ord", "m1": m1, "m2": m2})
        models_wg.append({
            "kind": "reg", "sigma": sigma_wg,
            "model": LGBMRegressor(**lgb_wg_kw, objective="huber").fit(X_wg_df, np.log1p(np.clip(pm_tr, 0, None)), sample_weight=w_base),
        })
        xgb_wg_kw = dict(
            n_estimators=500, learning_rate=0.025, max_depth=5, max_bin=128, min_child_weight=30,
            subsample=0.8, colsample_bytree=0.65, reg_alpha=1.5, reg_lambda=8.0,
            tree_method="hist", n_jobs=1, random_state=seed,
        )
        models_wg.append({"kind": "clf", "model": XGBClassifier(**xgb_wg_kw, eval_metric="mlogloss").fit(X_wg_df, y_tr, sample_weight=w_base)})
        models_wg.append({
            "kind": "reg", "sigma": sigma_wg,
            "model": XGBRegressor(**xgb_wg_kw).fit(X_wg_df, np.log1p(np.clip(pm_tr, 0, None)), sample_weight=w_base),
        })
        models_wg.append({
            "kind": "clf",
            "model": HistGradientBoostingClassifier(
                max_iter=350, learning_rate=0.025, max_leaf_nodes=23, max_depth=6,
                min_samples_leaf=70, l2_regularization=8.0, random_state=seed,
            ).fit(X_wg_df, y_tr, sample_weight=w_base),
        })

        # ---- Branch AC (Adaptive CAMS + Weather + GIOŚ, with 2x CAMS domain noise aug) ----
        X_ac_aug = pd.DataFrame(
            inject_cams_noise(X_ac_df, cams_noise_cols, h, seed=seed * 19 + h, copies=2),
            columns=AC_FEATS,
        )
        y_aug = np.tile(y_tr, 3)
        pm_aug = np.tile(pm_tr, 3)
        w_aug = np.concatenate([w_base * 0.4, w_base, w_base])

        lgb_ac_kw = dict(
            n_estimators=500, learning_rate=0.025, num_leaves=23, max_depth=6, max_bin=127,
            min_child_samples=75, subsample=0.8, subsample_freq=1, colsample_bytree=0.45,
            reg_alpha=1.5, reg_lambda=8.0, n_jobs=1, force_col_wise=True, random_state=seed, verbose=-1,
        )
        models_ac.append({"kind": "clf", "model": LGBMClassifier(**lgb_ac_kw).fit(X_ac_aug, y_aug, sample_weight=w_aug)})
        a1 = LGBMClassifier(**lgb_ac_kw).fit(X_ac_aug, (y_aug >= 1).astype(int), sample_weight=w_aug)
        a2 = LGBMClassifier(**lgb_ac_kw).fit(X_ac_aug, (y_aug >= 2).astype(int), sample_weight=w_aug)
        models_ac.append({"kind": "ord", "m1": a1, "m2": a2})
        models_ac.append({
            "kind": "reg", "sigma": sigma_ac,
            "model": LGBMRegressor(**lgb_ac_kw, objective="huber").fit(X_ac_aug, np.log1p(np.clip(pm_aug, 0, None)), sample_weight=w_aug),
        })
        xgb_ac_kw = dict(
            n_estimators=500, learning_rate=0.025, max_depth=5, max_bin=128, min_child_weight=35,
            subsample=0.8, colsample_bytree=0.45, reg_alpha=1.5, reg_lambda=8.0,
            tree_method="hist", n_jobs=1, random_state=seed,
        )
        models_ac.append({"kind": "clf", "model": XGBClassifier(**xgb_ac_kw, eval_metric="mlogloss").fit(X_ac_aug, y_aug, sample_weight=w_aug)})
        models_ac.append({
            "kind": "reg", "sigma": sigma_ac,
            "model": XGBRegressor(**xgb_ac_kw).fit(X_ac_aug, np.log1p(np.clip(pm_aug, 0, None)), sample_weight=w_aug),
        })
        models_ac.append({
            "kind": "clf",
            "model": HistGradientBoostingClassifier(
                max_iter=350, learning_rate=0.025, max_leaf_nodes=23, max_depth=6,
                min_samples_leaf=75, l2_regularization=8.0, random_state=seed,
            ).fit(X_ac_aug, y_aug, sample_weight=w_aug),
        })

    return h, models_ac, models_wg


def predict_eval(models_ac, models_wg, te_df):
    probs = np.zeros((len(te_df), 3), dtype=np.float64)
    hs = te_df["h"].to_numpy()
    for h in HORIZONS:
        m = hs == h
        X_ac = te_df.loc[m, AC_FEATS].astype(np.float32)
        X_wg = te_df.loc[m, WG_FEATS].astype(np.float32)
        p_ac = np.mean([eval_member(e, X_ac) for e in models_ac[h]], axis=0)
        p_wg = np.mean([eval_member(e, X_wg) for e in models_wg[h]], axis=0)
        p = np.exp(
            BLEND_W_AC * np.log(np.clip(p_ac, 1e-6, 1.0))
            + (1.0 - BLEND_W_AC) * np.log(np.clip(p_wg, 1e-6, 1.0))
        )
        probs[m] = p / p.sum(axis=1, keepdims=True)
    return probs


def main():
    t0 = time.perf_counter()
    daily = pd.read_csv(DATA, parse_dates=["date"])
    df, city_codes = prepare_dataset(daily)
    print(f"Prepared clean dataset: {df.shape} (AC={len(AC_FEATS)}, WG={len(WG_FEATS)})", flush=True)

    # 1. Honest chronological holdout evaluation: train <= 2023-12-24, 7-day gap, test = clean 2024
    eval_fit_mask = (df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-24")
    df_eval = add_anomalies(add_debias(df.copy(), eval_fit_mask), eval_fit_mask)
    tr_eval = df_eval[df_eval["date"] <= "2023-12-24"]
    te_eval = df_eval[(df_eval["date"] >= "2024-01-01") & (df_eval["date"] <= "2024-12-31")]

    print(f"Step 1/2: Evaluating on frozen 2024 holdout (train={len(tr_eval)}, test={len(te_eval)})...", flush=True)
    eval_ac, eval_wg = {}, {}
    with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context("spawn")) as pool:
        for h, mac, mwg in pool.map(fit_horizon_bundle, [(h, tr_eval[tr_eval["h"] == h]) for h in HORIZONS]):
            eval_ac[h], eval_wg[h] = mac, mwg

    probs_te = predict_eval(eval_ac, eval_wg, te_eval)
    yt = te_eval["target"].to_numpy()
    hs = te_eval["h"].to_numpy()
    pred = probs_te.argmax(axis=1)
    acc = float(accuracy_score(yt, pred))
    bal = float(balanced_accuracy_score(yt, pred))
    f1 = float(f1_score(yt, pred, average="macro"))
    ll = float(log_loss(yt, probs_te, labels=[0, 1, 2]))
    bin_acc = float(accuracy_score((yt >= 1).astype(int), (pred >= 1).astype(int)))
    per_h = {int(h): round(float(accuracy_score(yt[hs == h], pred[hs == h])), 4) for h in HORIZONS}
    print(f"  VERIFIED 2024 TEST: acc={acc:.4f} bal={bal:.4f} f1={f1:.4f} ll={ll:.4f} bin(>15)={bin_acc:.4f}", flush=True)
    print(f"  per-h: {per_h}", flush=True)
    print("  CM:\n", confusion_matrix(yt, pred, labels=[0, 1, 2]), flush=True)

    # 2. Refit same recipe on full clean dataset through 2024-12-31 for live production
    print("\nStep 2/2: Refitting production bundle on full clean 2016-2024...", flush=True)
    prod_fit_mask = df["date"] >= "2022-01-01"
    df_prod = add_anomalies(add_debias(df.copy(), prod_fit_mask), prod_fit_mask)
    prod_ac, prod_wg = {}, {}
    with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context("spawn")) as pool:
        for h, mac, mwg in pool.map(fit_horizon_bundle, [(h, df_prod[df_prod["h"] == h]) for h in HORIZONS]):
            prod_ac[h], prod_wg[h] = mac, mwg

    fit = df_prod[prod_fit_mask & df_prod["pm_i0"].notna()]
    tables = {
        "bias_cm": fit.groupby(["city", "month"])["cams_err_i0"].mean().to_dict(),
        "bias_all": float(fit["cams_err_i0"].mean()),
        "clim_pm": fit.groupby(["city", "month"])["pm_i0"].mean().to_dict(),
        "clim_pm_all": float(fit["pm_i0"].mean()),
        "clim_cams": fit.groupby(["city", "month"])["cams_pm"].mean().to_dict(),
        "clim_cams_all": float(fit["cams_pm"].mean()),
        "city_codes": city_codes,
    }
    city_coords = {
        c: (float(g["lat"].dropna().iloc[0]), float(g["lon"].dropna().iloc[0]))
        for c, g in daily.groupby("city")
    }
    medians = df_prod[AC_FEATS].median().fillna(0.0).to_dict()

    bundle = {
        "version": 2,
        "blend_w_ac": BLEND_W_AC,
        "models_ac": prod_ac,
        "models_wg": prod_wg,
        "features_ac": AC_FEATS,
        "features_wg": WG_FEATS,
        "features": AC_FEATS,
        "medians": {k: float(v) for k, v in medians.items()},
        "tables": tables,
        "city_coords": city_coords,
        "meta": {
            "trained_through": str(df_prod["date"].max().date()),
            "cities": sorted(city_coords),
            "horizons": list(HORIZONS),
            "feature_set": "dual_branch_adaptive_v2",
            "test_2024_accuracy": round(acc, 4),
            "test_2024_balanced_accuracy": round(bal, 4),
            "test_2024_f1": round(f1, 4),
            "test_2024_log_loss": round(ll, 4),
            "test_2024_binary_over_15": round(bin_acc, 4),
            "test_2024_per_h": per_h,
            "protocol": "train<=2023-12-24 (luka 7 dni), czysty test 2024 (bez NaN)",
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp_out = OUT + ".tmp"
    joblib.dump(bundle, tmp_out, compress=3)
    os.replace(tmp_out, OUT)
    size_mb = os.path.getsize(OUT) / 1e6
    print(f"Saved {OUT} ({size_mb:.1f} MB, total {time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
