"""Iteracja 7 (FINALNA) — ostatnia dźwignia: mocniejszy bagging v8 + blend z v9.

- FEATS_C (v8): refit trainval z 15 seedami (zamiast 5).
- FEATS_X (v9): 5 seedów; waga blendu alfa wybierana WYŁĄCZNIE na val (faza 1: modele
  trenowane na train), potem aplikowana do modeli refit na trainval. Bez zerkania w test.
Konfiguracje per-h zamrożone z v8 (wybrane na val w iteracji 5).
Protokół bez zmian: train <= 2023-09-30, val Q4-2023, test 2024, gap 7 dni.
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
from train_daily6 import add_cams_extra

DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext.csv")
HORIZONS = (1, 2, 3, 4, 5)
SEEDS_5 = (42, 7, 2024, 13, 777)
SEEDS_15 = (42, 7, 2024, 13, 777, 1, 2, 3, 4, 5, 101, 202, 303, 404, 505)
# zamrożone z v8 (val tuning w train_daily5)
CFG8 = {
    1: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), 2.0),
    2: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), None),
    3: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), 2.0),
    4: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
    5: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
}
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)

EXTRA = ["pm_anom_i0", "cams_anom_d", "dry_days_i0", "pm_max3_i0", "pm_haz5_i0", "cams_trend"]
PATH = ["cams_dm1", "cams_dm2", "cams_slope1", "w_prev_blh_night_min", "w_prev_wind_night_min",
        "w_prev_rain", "w_prev_inversion", "pm_i3", "pm_mean14", "cams_i2", "cams_mean3_i",
        "cams_err_mean3_i"]
LITE = ["oth_cams_d", "cams_gap_d"]
XTRA = ["cams_so2", "cams_co", "cams_aod", "cams_so2_i0", "cams_co_i0", "cams_aod_i0",
        "cams_so2_pm", "cams_co_pm"]
FEATS_C = [f for f in V2_FULL + DEBIAS + EXTRA + PATH + LITE if f != "h"]
FEATS_X = FEATS_C + XTRA


def fit_probs(df, feats, seeds, kw, hl, X):
    tr_h = df
    w = recency_weights(tr_h["date"], hl) if hl else None
    p = np.zeros((len(X), 3))
    for seed in seeds:
        m = fit_clf_w(tr_h, feats, seed=seed, sample_weight=w, **kw)
        p += m.predict_proba(X[feats]) / len(seeds)
    return p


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
    trainval = data[train_mask | val_mask]
    y_train = trainval["target"].to_numpy()
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    yv, hv = val["target"].to_numpy(), val["h"].to_numpy()
    print(f"wiersze: {data.shape}  train={len(train)} val={len(val)} test={len(test)}", flush=True)

    # ---- faza 1: waga blendu alfa na VAL (modele trenowane tylko na train) ----
    val_pc = np.zeros((len(val), 3))
    val_px = np.zeros((len(val), 3))
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        vm = (hv == h)
        val_pc[vm] = fit_probs(tr_h, FEATS_C, SEEDS_5, kw, hl, val.loc[vm])
        val_px[vm] = fit_probs(tr_h, FEATS_X, SEEDS_5, kw, hl, val.loc[vm])
        print(f"  faza1 h={h} gotowe", flush=True)
    acc_c_val = accuracy_score(yv, val_pc.argmax(axis=1))
    acc_x_val = accuracy_score(yv, val_px.argmax(axis=1))
    print(f"  val: FEATS_C acc={acc_c_val:.4f}  FEATS_X acc={acc_x_val:.4f}", flush=True)
    best_alpha, best_val = 0.0, acc_c_val
    for a in ALPHAS:
        acc = accuracy_score(yv, ((1 - a) * val_pc + a * val_px).argmax(axis=1))
        print(f"    alfa={a:.1f} -> val acc={acc:.4f}", flush=True)
        if acc > best_val:
            best_val, best_alpha = acc, a
    print(f"  wybrany alfa (val) = {best_alpha}", flush=True)

    # ---- faza 2: refit na trainval, ewaluacja na teście ----
    test_pc = np.zeros((len(test), 3))
    test_px = np.zeros((len(test), 3))
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = trainval[trainval["h"] == h]
        tm = (hs == h)
        test_pc[tm] = fit_probs(tr_h, FEATS_C, SEEDS_15, kw, hl, test.loc[tm])
        print(f"  faza2 C15 h={h} gotowe", flush=True)
        if best_alpha > 0:
            test_px[tm] = fit_probs(tr_h, FEATS_X, SEEDS_5, kw, hl, test.loc[tm])
            print(f"  faza2 X5 h={h} gotowe", flush=True)

    pred_c = test_pc.argmax(axis=1)
    report("FINAL-A v8 FEATS_C (trainval, 15 seedow)", metrics(yt, pred_c, y_train),
           per_h_acc(yt, pred_c, hs))

    if best_alpha > 0:
        prob_b = (1 - best_alpha) * test_pc + best_alpha * test_px
        pred_b = prob_b.argmax(axis=1)
        m = report(f"FINAL-B blend alfa={best_alpha} (trainval)",
                   metrics(yt, pred_b, y_train), per_h_acc(yt, pred_b, hs))
    else:
        pred_b, m = pred_c, metrics(yt, pred_c, y_train)
        print("  FINAL-B: alfa=0 -> blend = FINAL-A", flush=True)
    print("  macierz pomylek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_b)
    f1 = f1_score(yt, pred_b, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
