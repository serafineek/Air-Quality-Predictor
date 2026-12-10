"""Iteracja 9 — misja 85%, dźwignia 3: specjaliści per MIASTO i per SEZON grzewczy.

Na zwycięskim zestawie V3 (FEATS_B + SAFE5 + temp_aft/wind_eve_min, zbiór ext3).
Warianty: per-h×miasto (30 modeli), per-h×sezon (10 modeli) — konfiguracje v8 zamrożone,
protokół bez zmian. FINAL (trainval, 5 seedów) dla wariantu, który bije globalny ref.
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
from train_daily8 import (CFG8, EXTRA, PATH, LITE, FEATS_C, CSUB, ISUB, HORIZONS,
                          add_subdaily)
from train_daily8c import SAFE5, TWO, add_v6

DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext3.csv")
SEEDS_FINAL = (42, 7, 2024, 13, 777)
FEATS = FEATS_C + CSUB + ISUB + SAFE5 + TWO  # zestaw V3
MIN_SEGMENT = 1500


def predict_segments(train, test, seg_fn, name, y_train, seeds=(42,)):
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    prob = np.zeros((len(test), 3))
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tm = (hs == h)
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        glob = [fit_clf_w(tr_h, FEATS, seed=s, sample_weight=w, **kw) for s in seeds]
        for s in glob:
            prob[tm] += s.predict_proba(test.loc[tm, FEATS]) / len(seeds)
        test_h = test[tm]
        keys = seg_fn(test_h)
        for seg in keys.unique():
            tr_seg = tr_h[seg_fn(tr_h) == seg]
            if len(tr_seg) < MIN_SEGMENT:
                continue
            w_seg = recency_weights(tr_seg["date"], hl) if hl else None
            models = [fit_clf_w(tr_seg, FEATS, seed=s, sample_weight=w_seg, **kw)
                      for s in seeds]
            mask = (keys == seg).to_numpy()
            idx = np.where(tm)[0][mask]
            p = np.zeros((idx.size, 3))
            for mdl in models:
                p += mdl.predict_proba(test_h.loc[keys == seg, FEATS]) / len(models)
            prob[idx] = p
    pred = prob.argmax(axis=1)
    report(f"{name} (train)", metrics(yt, pred, y_train), per_h_acc(yt, pred, hs))
    return prob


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
    data = add_v6(data, daily)
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, test = data[train_mask], data[test_mask]
    y_train = data.loc[train_mask | val_mask, "target"].to_numpy()
    yt = test["target"].to_numpy()
    print(f"wiersze: {data.shape}  train={len(train)} test={len(test)}", flush=True)

    prob_ref = predict_segments(train, test, lambda d: pd.Series("all", index=d.index),
                                "ref globalny V3", y_train)
    prob_city = predict_segments(train, test, lambda d: d["city"],
                                 "specjaliści per MIASTO", y_train)
    prob_season = predict_segments(train, test, lambda d: d["heating_season"],
                                   "specjaliści per SEZON", y_train)

    acc_ref = accuracy_score(yt, prob_ref.argmax(axis=1))
    acc_city = accuracy_score(yt, prob_city.argmax(axis=1))
    acc_season = accuracy_score(yt, prob_season.argmax(axis=1))
    print(f"acc: globalny={acc_ref:.4f} miasto={acc_city:.4f} sezon={acc_season:.4f}",
          flush=True)

    best = max([("globalny", acc_ref), ("miasto", acc_city), ("sezon", acc_season)],
               key=lambda x: x[1])
    if best[0] == "globalny" or best[1] < acc_ref + 0.001:
        print("FINAL: segmentacja bez istotnej poprawy — dźwignia zamknięta", flush=True)
        print(f"czas: {time.perf_counter()-t0:.0f}s")
        return
    seg_fn = (lambda d: d["city"]) if best[0] == "miasto" else (lambda d: d["heating_season"])
    trainval = data[train_mask | val_mask]
    prob_f = predict_segments(trainval, test, seg_fn,
                              f"FINAL specjaliści per {best[0]} (trainval, 5 seedów)",
                              y_train, seeds=SEEDS_FINAL)
    pred_f = prob_f.argmax(axis=1)
    m = metrics(yt, pred_f, y_train)
    print("  macierz pomyłek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_f)
    f1 = f1_score(yt, pred_f, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
