"""Iteracja 5 — cechy TRAJEKTORII (dni posrednie I->D) + CAMS-spatial-lite + blend LGBM+XGB.

Nowe cechy (wszystkie policzalne produkcyjnie z prognozy CAMS/pogody):
- cams_dm1/cams_dm2: prognoza CAMS na dzien D-1 i D-2 (dni posrednie; dla h>=2 nowa informacja),
- cams_slope1: cams_pm(D) - cams_pm(D-1) (narastanie epizodu),
- w_prev_*: pogoda dnia D-1 (BLH nocne min, wiatr nocny min, opady, inwersja) - kumulacja,
- pm_i3, pm_mean14: dluzsza historia pomiarow,
- cams_i2, cams_mean3_i, cams_err_mean3_i: mocniejszy sygnal debiasu (blad CAMS z 3 dni),
- cams_gap_d: cams_pm(D) - srednia CAMS innych miast(D) (gradient regionalny, bez pomiarow!).
Blend: LGBM + XGB (waga na val). FINAL: trainval, 5 seedow.

Protokol bez zmian: train <= 2023-09-30, val Q4-2023, test 2024.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

sys.path.insert(0, "/tmp")
from train_daily2 import (CAL, CAMS, CAMS_ERR, DEBIAS, GEO, HIST, SPATIAL, V2_FULL,
                          WEATHER, add_debias, build_rows, classify, metrics, per_h_acc,
                          report, split)
from train_daily3 import (add_anomalies, add_episode_features, fit_clf_w, recency_weights)

RANDOM_STATE = 42
DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext.csv")
HORIZONS = (1, 2, 3, 4, 5)
SEEDS_FINAL = (42, 7, 2024, 13, 777)

GRID_PARAMS = [
    dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30),
    dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40),
]
HALFLIVES = [None, 2.0]


def add_path_features(data, daily):
    """Cechy trajektorii dni I->D i dluzszej historii — wszystkie znane w chwili I."""
    d = daily[["city", "date", "cams_pm", "pm2_5"]].copy()
    # CAMS na D-1 i D-2 oraz pogoda na D-1
    prev1 = daily.rename(columns={
        "cams_pm": "cams_dm1", "blh_night_min": "w_prev_blh_night_min",
        "wind_night_min": "w_prev_wind_night_min", "rain": "w_prev_rain",
        "inversion": "w_prev_inversion",
    })[["city", "date", "cams_dm1", "w_prev_blh_night_min", "w_prev_wind_night_min",
        "w_prev_rain", "w_prev_inversion"]]
    prev1["date"] = prev1["date"] + pd.Timedelta(days=1)
    prev2 = daily.rename(columns={"cams_pm": "cams_dm2"})[["city", "date", "cams_dm2"]]
    prev2["date"] = prev2["date"] + pd.Timedelta(days=2)
    out = data.merge(prev1, on=["city", "date"], how="left")
    out = out.merge(prev2, on=["city", "date"], how="left")
    out["cams_slope1"] = out["cams_pm"] - out["cams_dm1"]

    # dluzsza historia pomiarow i bledow CAMS w dniach I, I-1, I-2
    frames = []
    for city, g in daily.groupby("city"):
        g = g.sort_values("date").reset_index(drop=True)
        pm, cams = g["pm2_5"], g["cams_pm"]
        err = cams - pm
        f = pd.DataFrame({
            "city": city, "issue_date": g["date"],
            "pm_i3": pm.shift(3),
            "pm_mean14": pm.rolling(14, min_periods=7).mean(),
            "cams_i2": cams.shift(2),
            "cams_mean3_i": cams.rolling(3, min_periods=2).mean(),
            "cams_err_mean3_i": err.rolling(3, min_periods=2).mean(),
        })
        frames.append(f)
    extra = pd.concat(frames, ignore_index=True)
    out = out.copy()
    out["issue_date"] = out["date"] - pd.to_timedelta(out["h"], unit="D")
    return out.merge(extra, on=["city", "issue_date"], how="left")


def fit_xgb(train, feats, seed=RANDOM_STATE):
    model = XGBClassifier(
        n_estimators=900, learning_rate=0.04, max_depth=8, subsample=0.85,
        colsample_bytree=0.85, tree_method="hist", n_jobs=-1, random_state=seed,
        eval_metric="mlogloss",
    )
    w = compute_sample_weight("balanced", train["target"])
    model.fit(train[feats], train["target"], sample_weight=w)
    return model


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
    # gradient regionalny CAMS (bez pomiarow innych miast!)
    data["cams_gap_d"] = data["cams_pm"] - data["oth_cams_d"]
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
    # produkcyjny zestaw C: bez cech wymagajacych pomiarow innych miast
    FEATS_C = [f for f in V2_FULL + DEBIAS + EXTRA + PATH + LITE if f != "h"]

    # referencja: najlepszy dotychczasowy (specjalisci bez nowych cech) — dla porownania
    FEATS_A = [f for f in V2_FULL + DEBIAS + EXTRA if f != "h"]
    pred_ref = np.full(len(test), -1)
    for h in HORIZONS:
        tr_h = train[train["h"] == h]
        m = fit_clf_w(tr_h, FEATS_A, num_leaves=31, learning_rate=0.05,
                      n_estimators=1200, min_child_samples=30)
        pred_ref[hs == h] = m.predict(test.loc[hs == h, FEATS_A])
    report("ref. specjalisci zestaw A (train)", metrics(yt, pred_ref, y_train),
           per_h_acc(yt, pred_ref, hs))

    # ---- strojenie per horyzont na val (LGBM, FEATS_C) ----
    best_cfg = {}
    for h in HORIZONS:
        tr_h = train[train["h"] == h]
        v_h = val[val["h"] == h]
        best_acc, best = -1, None
        for kw in GRID_PARAMS:
            for hl in HALFLIVES:
                w = recency_weights(tr_h["date"], hl) if hl else None
                m = fit_clf_w(tr_h, FEATS_C, sample_weight=w, **kw)
                acc = accuracy_score(v_h["target"], m.predict(v_h[FEATS_C]))
                if acc > best_acc:
                    best_acc, best = acc, (kw, hl)
        best_cfg[h] = best
        print(f"  h={h}: val acc={best_acc:.4f} params={best[0]} hl={best[1]}", flush=True)

    # specjalisci FEATS_C (train-only) -> test
    pred_c = np.full(len(test), -1)
    for h in HORIZONS:
        kw, hl = best_cfg[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m = fit_clf_w(tr_h, FEATS_C, sample_weight=w, **kw)
        pred_c[hs == h] = m.predict(test.loc[hs == h, FEATS_C])
    report("specjalisci FEATS_C (train)", metrics(yt, pred_c, y_train),
           per_h_acc(yt, pred_c, hs))

    # ---- blend z XGB: waga na val ----
    blend_w = {}
    prob_lgb_val, prob_lgb_test = {}, {}
    prob_xgb_val, prob_xgb_test = {}, {}
    for h in HORIZONS:
        kw, hl = best_cfg[h]
        tr_h = train[train["h"] == h]
        v_h = val[val["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m = fit_clf_w(tr_h, FEATS_C, sample_weight=w, **kw)
        prob_lgb_val[h] = m.predict_proba(v_h[FEATS_C])
        prob_lgb_test[h] = m.predict_proba(test.loc[hs == h, FEATS_C])
        mx = fit_xgb(tr_h, FEATS_C)
        prob_xgb_val[h] = mx.predict_proba(v_h[FEATS_C])
        prob_xgb_test[h] = mx.predict_proba(test.loc[hs == h, FEATS_C])
        yv = v_h["target"].to_numpy()
        best_a, best_acc = 0.0, -1
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            p = (1 - a) * prob_lgb_val[h] + a * prob_xgb_val[h]
            acc = accuracy_score(yv, p.argmax(axis=1))
            if acc > best_acc:
                best_acc, best_a = acc, a
        blend_w[h] = best_a
        acc_xgb = accuracy_score(yv, prob_xgb_val[h].argmax(axis=1))
        print(f"  h={h}: xgb_val={acc_xgb:.4f} blend xgb={best_a} (val={best_acc:.4f})",
              flush=True)

    pred_blend = np.full(len(test), -1)
    for h in HORIZONS:
        a = blend_w[h]
        p = (1 - a) * prob_lgb_test[h] + a * prob_xgb_test[h]
        pred_blend[hs == h] = p.argmax(axis=1)
    report("specjalisci LGBM+XGB (train)", metrics(yt, pred_blend, y_train),
           per_h_acc(yt, pred_blend, hs))

    # ---- FINAL: trainval refit, seed bagging, blend wg val ----
    trainval = data[train_mask | val_mask]
    prob_final = np.zeros((len(test), 3))
    for h in HORIZONS:
        kw, hl = best_cfg[h]
        a = blend_w[h]
        tr_h = trainval[trainval["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        tm = (hs == h)
        for seed in SEEDS_FINAL:
            m = fit_clf_w(tr_h, FEATS_C, seed=seed, sample_weight=w, **kw)
            prob_final[tm] += (1 - a) * m.predict_proba(test.loc[tm, FEATS_C]) / len(SEEDS_FINAL)
        if a > 0:
            for seed in SEEDS_FINAL[:3]:
                mx = fit_xgb(tr_h, FEATS_C, seed=seed)
                prob_final[tm] += a * mx.predict_proba(test.loc[tm, FEATS_C]) / len(SEEDS_FINAL[:3])
        print(f"  FINAL h={h} gotowy (xgb={a})", flush=True)
    pred_final = prob_final.argmax(axis=1)
    m = report("FINAL v8 (trainval, blend, 5 seedow)", metrics(yt, pred_final, y_train),
               per_h_acc(yt, pred_final, hs))
    print("  macierz pomylek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_final)
    f1 = f1_score(yt, pred_final, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
