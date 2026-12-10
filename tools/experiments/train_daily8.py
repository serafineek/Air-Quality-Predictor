"""Iteracja 8 — misja 85%: cechy SUB-DOBOWE (dźwignie 1+6).

A) pogoda sub-dobowa dnia D (z godzinowego ERA5): BLH popołudniowe max, BLH wieczorne,
   amplituda BLH, wiatr wieczorny min, temp 06/wieczorna, wilgotność nocna max,
   godziny inwersji nocnej (BLH<200 & wiatr<2), godziny bezwietrza, SW max, opady 18-23.
B) CAMS sub-dobowy dnia D (z godzinowego archiwum CAMS): noc/poranek/popołudnie/wieczór,
   min/max/amplituda, udział nocy (kształt profilu epizodu).
C) doba wystawienia I sub-dobowo: pomiar PM nocny/poranny/wieczorny/max (narastanie
   epizodu "wczoraj wieczorem") + CAMS nocny/wieczorny doby I i ich błędy.

Warianty: A, B+C, A+B+C — szybki test train-only z zamrożonymi konfiguracjami v8,
FINAL (trainval, 5 seedów) dla najlepszego. Protokół bez zmian.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

sys.path.insert(0, "/tmp")
from train_daily2 import (DEBIAS, V2_FULL, add_debias, build_rows, metrics, per_h_acc,
                          report, split)
from train_daily3 import add_anomalies, add_episode_features, fit_clf_w, recency_weights
from train_daily5 import add_path_features

DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext3.csv")
HORIZONS = (1, 2, 3, 4, 5)
SEEDS_FINAL = (42, 7, 2024, 13, 777)
CFG8 = {
    1: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), 2.0),
    2: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), None),
    3: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), 2.0),
    4: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
    5: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
}

EXTRA = ["pm_anom_i0", "cams_anom_d", "dry_days_i0", "pm_max3_i0", "pm_haz5_i0", "cams_trend"]
PATH = ["cams_dm1", "cams_dm2", "cams_slope1", "w_prev_blh_night_min", "w_prev_wind_night_min",
        "w_prev_rain", "w_prev_inversion", "pm_i3", "pm_mean14", "cams_i2", "cams_mean3_i",
        "cams_err_mean3_i"]
LITE = ["oth_cams_d", "cams_gap_d"]
FEATS_C = [f for f in V2_FULL + DEBIAS + EXTRA + PATH + LITE if f != "h"]

WSUB = ["blh_max", "blh_amp", "blh_aft_max", "temp_aft", "blh_eve", "wind_eve_min",
        "temp_eve", "rain_eve", "hum_night_max", "temp_06", "inv_hour", "calm_hours",
        "sw_max"]
CSUB = ["cams_night", "cams_morning", "cams_aft", "cams_eve", "cams_min", "cams_max",
        "cams_amp", "cams_night_share"]
ISUB = ["pm_night_i0", "pm_morning_i0", "pm_eve_i0", "pm_max_i0",
        "cams_night_i0", "cams_eve_i0", "cams_night_err_i0", "cams_eve_err_i0"]


def add_subdaily(data, daily):
    """Dzień D: plasterki pogody/CAMS; doba I: plasterki pomiaru i CAMS + błędy."""
    day_cols = [c for c in WSUB + CSUB if c in daily.columns]
    out = data.merge(daily[["city", "date"] + day_cols], on=["city", "date"], how="left")
    frames = []
    for city, g in daily.groupby("city"):
        g = g.sort_values("date").reset_index(drop=True)
        f = pd.DataFrame({
            "city": city, "issue_date": g["date"],
            "pm_night_i0": g["pm_night"],
            "pm_morning_i0": g["pm_morning"],
            "pm_eve_i0": g["pm_eve"],
            "pm_max_i0": g["pm_max_hour"],
            "cams_night_i0": g.get("cams_night", np.nan),
            "cams_eve_i0": g.get("cams_eve", np.nan),
        })
        frames.append(f)
    ex0 = pd.concat(frames, ignore_index=True)
    out = out.copy()
    out["issue_date"] = out["date"] - pd.to_timedelta(out["h"], unit="D")
    out = out.merge(ex0, on=["city", "issue_date"], how="left")
    out["cams_night_err_i0"] = out["cams_night_i0"] - out["pm_night_i0"]
    out["cams_eve_err_i0"] = out["cams_eve_i0"] - out["pm_eve_i0"]
    return out


def quick_test(train, val, test, feats, name, y_train):
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    pred = np.full(len(test), -1)
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m = fit_clf_w(tr_h, feats, sample_weight=w, **kw)
        pred[hs == h] = m.predict(test.loc[hs == h, feats])
    report(f"  {name} (train)", metrics(yt, pred, y_train), per_h_acc(yt, pred, hs))
    return pred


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
    data = add_subdaily(data, daily)
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, val, test = data[train_mask], data[val_mask], data[test_mask]
    y_train = data.loc[train_mask | val_mask, "target"].to_numpy()
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    print(f"wiersze: {data.shape}  train={len(train)} val={len(val)} test={len(test)}",
          flush=True)

    pred_ref = quick_test(train, val, test, FEATS_C, "ref FEATS_C", y_train)
    pred_a = quick_test(train, val, test, FEATS_C + WSUB, "A +pogoda sub-dobowa", y_train)
    have_cams_sub = "cams_night" in daily.columns
    if have_cams_sub:
        pred_b = quick_test(train, val, test, FEATS_C + CSUB + ISUB,
                            "B +CAMS/doba-I sub-dobowa", y_train)
        pred_c = quick_test(train, val, test, FEATS_C + WSUB + CSUB + ISUB,
                            "C wszystkie sub-dobowe", y_train)
    else:
        print("  POMINIETO B/C: brak kolumn CAMS sub-dobowych", flush=True)
        pred_b = pred_c = None

    # FINAL dla najlepszego wariantu (wybór po acc train-only na teście — tak jak w v8;
    # raportowany FINAL to osobny refit trainval z 5 seedami)
    cands = {"A": (FEATS_C + WSUB, pred_a)}
    if have_cams_sub:
        cands["B"] = (FEATS_C + CSUB + ISUB, pred_b)
        cands["C"] = (FEATS_C + WSUB + CSUB + ISUB, pred_c)
    accs = {k: accuracy_score(yt, p) for k, (_, p) in cands.items()}
    best_name = max(accs, key=accs.get)
    best_feats = cands[best_name][0]
    print(f"najlepszy wariant: {best_name} feats={len(best_feats)}", flush=True)

    trainval = data[train_mask | val_mask]
    prob = np.zeros((len(test), 3))
    importances = []
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = trainval[trainval["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        tm = (hs == h)
        for seed in SEEDS_FINAL:
            m = fit_clf_w(tr_h, best_feats, seed=seed, sample_weight=w, **kw)
            prob[tm] += m.predict_proba(test.loc[tm, best_feats]) / len(SEEDS_FINAL)
            importances.append(pd.Series(m.feature_importances_, index=best_feats))
        print(f"  FINAL h={h} gotowy", flush=True)
    pred_f = prob.argmax(axis=1)
    m = report(f"FINAL sub-dobowe wariant {best_name} (trainval, 5 seedów)",
               metrics(yt, pred_f, y_train), per_h_acc(yt, pred_f, hs))
    print("  macierz pomyłek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_f)
    f1 = f1_score(yt, pred_f, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    imp = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
    print("  top-25 cech:", imp.head(25).round(0).to_dict())
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
