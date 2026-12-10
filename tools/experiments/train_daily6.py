"""Iteracja 6 — jak v8 (FEATS_C) + dodatkowe markery emisji z CAMS: SO2, CO, AOD.

SO2/CO z inwentarzy emisji CAMS (spalanie w sezonie grzewczym) — ostatnia niewykorzystana
informacja we wskazanych dźwigniach. Protokol bez zmian: train <= 2023-09-30,
val Q4-2023, test 2024. Specjalisci per-h, FINAL = trainval + 5 seedow.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, "/tmp")
from train_daily2 import (DEBIAS, V2_FULL, add_debias, build_rows, metrics, per_h_acc,
                          report, split)
from train_daily3 import add_anomalies, add_episode_features, fit_clf_w, recency_weights
from train_daily5 import add_path_features

RANDOM_STATE = 42
DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext.csv")
CAMS_EXTRA = "/app/data/cams_extra_daily.csv"
HORIZONS = (1, 2, 3, 4, 5)
SEEDS_FINAL = (42, 7, 2024, 13, 777)

GRID_PARAMS = [
    dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30),
    dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40),
]
HALFLIVES = [None, 2.0]


def add_cams_extra(data, daily):
    extra = pd.read_csv(CAMS_EXTRA, parse_dates=["date"])
    out = data.merge(extra, on=["city", "date"], how="left")
    frames = []
    for city, g in daily.groupby("city"):
        g = g.sort_values("date").reset_index(drop=True)
        g = g.merge(extra[extra["city"] == city], on=["city", "date"], how="left")
        f = pd.DataFrame({
            "city": city, "issue_date": g["date"],
            "cams_so2_i0": g["cams_so2"],
            "cams_co_i0": g["cams_co"],
            "cams_aod_i0": g["cams_aod"],
        })
        frames.append(f)
    ex0 = pd.concat(frames, ignore_index=True)
    out = out.copy()
    out["issue_date"] = out["date"] - pd.to_timedelta(out["h"], unit="D")
    out = out.merge(ex0, on=["city", "issue_date"], how="left")
    out["cams_so2_pm"] = out["cams_so2"] / out["cams_pm"].clip(lower=1)
    out["cams_co_pm"] = out["cams_co"] / out["cams_pm"].clip(lower=1)
    return out


def main():
    t0 = time.perf_counter()
    daily = pd.read_csv(DATA, parse_dates=["date"])
    data = build_rows(daily).dropna(subset=["target"]).reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    data = add_debias(data, train_mask)
    data = add_anomalies(data, train_mask)
    data = add_episode_features(data, daily)
    data["cams_trend"] = data["cams_pm"] - data["cams_i0"]
    data = add_path_features(data, daily)
    data["cams_gap_d"] = data["cams_pm"] - data["oth_cams_d"]
    data = add_cams_extra(data, daily)
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, val, test = data[train_mask], data[val_mask], data[test_mask]
    y_train = data.loc[train_mask | val_mask, "target"].to_numpy()
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    print(f"wiersze: {data.shape}  train={len(train)} val={len(val)} test={len(test)}",
          flush=True)

    EXTRA = ["pm_anom_i0", "cams_anom_d", "dry_days_i0", "pm_max3_i0", "pm_haz5_i0",
             "cams_trend"]
    PATH = ["cams_dm1", "cams_dm2", "cams_slope1", "w_prev_blh_night_min",
            "w_prev_wind_night_min", "w_prev_rain", "w_prev_inversion",
            "pm_i3", "pm_mean14", "cams_i2", "cams_mean3_i", "cams_err_mean3_i"]
    LITE = ["oth_cams_d", "cams_gap_d"]
    XTRA = ["cams_so2", "cams_co", "cams_aod", "cams_so2_i0", "cams_co_i0", "cams_aod_i0",
            "cams_so2_pm", "cams_co_pm"]
    FEATS_C = [f for f in V2_FULL + DEBIAS + EXTRA + PATH + LITE if f != "h"]
    FEATS_X = FEATS_C + XTRA

    # ---- strojenie per horyzont na val (FEATS_X) ----
    best_cfg = {}
    for h in HORIZONS:
        tr_h = train[train["h"] == h]
        v_h = val[val["h"] == h]
        best_acc, best = -1, None
        for kw in GRID_PARAMS:
            for hl in HALFLIVES:
                w = recency_weights(tr_h["date"], hl) if hl else None
                m = fit_clf_w(tr_h, FEATS_X, sample_weight=w, **kw)
                acc = accuracy_score(v_h["target"], m.predict(v_h[FEATS_X]))
                if acc > best_acc:
                    best_acc, best = acc, (kw, hl)
        best_cfg[h] = best
        print(f"  h={h}: val acc={best_acc:.4f} params={best[0]} hl={best[1]}", flush=True)

    # specjalisci FEATS_X (train-only) -> test
    pred_x = np.full(len(test), -1)
    for h in HORIZONS:
        kw, hl = best_cfg[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m = fit_clf_w(tr_h, FEATS_X, sample_weight=w, **kw)
        pred_x[hs == h] = m.predict(test.loc[hs == h, FEATS_X])
    report("specjalisci FEATS_X +SO2/CO/AOD (train)", metrics(yt, pred_x, y_train),
           per_h_acc(yt, pred_x, hs))

    # ---- FINAL: trainval refit, 5 seedow ----
    trainval = data[train_mask | val_mask]
    prob_final = np.zeros((len(test), 3))
    importances = []
    for h in HORIZONS:
        kw, hl = best_cfg[h]
        tr_h = trainval[trainval["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        tm = (hs == h)
        for seed in SEEDS_FINAL:
            m = fit_clf_w(tr_h, FEATS_X, seed=seed, sample_weight=w, **kw)
            prob_final[tm] += m.predict_proba(test.loc[tm, FEATS_X]) / len(SEEDS_FINAL)
            importances.append(pd.Series(m.feature_importances_, index=FEATS_X))
        print(f"  FINAL h={h} gotowy", flush=True)
    pred_final = prob_final.argmax(axis=1)
    m = report("FINAL v9 FEATS_X (trainval, 5 seedow)", metrics(yt, pred_final, y_train),
               per_h_acc(yt, pred_final, hs))
    print("  macierz pomylek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_final)
    f1 = f1_score(yt, pred_final, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    imp = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
    print("  top-20 cech:", imp.head(20).round(0).to_dict())
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
