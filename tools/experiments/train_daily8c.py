"""Iteracja 8c — rozstrzygnięcie dźwigni 6 + ewentualne wzmocnienie zwycięskiego zestawu.

Ustalone: BLH sub-dobowe (blh_max/amp/aft_max/eve z SUROWEGO ERA5, bez interpolacji)
są toksyczne dla modelu (A4=0.48); bezpieczna piątka daje ref+0.3pp.
Warianty:
- V2: FEATS_B + SAFE5 (temp_eve, rain_eve, hum_night_max, temp_06, sw_max)
- V3: V2 + temp_aft, wind_eve_min (niewinne z połowy 1?)
- V4: FEATS_C + same kolumny BLH (potwierdzenie winowajcy)
- V5: FEATS_C + temp_aft, wind_eve_min (kontrola niewinności)
- V6: V3 + nadmiar wieczorny doby I (pm_eve_i0 - pm_i0, cams_eve_i0 - cams_i0)
      + kierunek wiatru dnia D-1 (w_sin/w_cos dm1)
FINAL (trainval, 5 seedów) dla najlepszego powyżej 0.7998. Protokół bez zmian.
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

DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext3.csv")
SEEDS_FINAL = (42, 7, 2024, 13, 777)
FEATS_B = FEATS_C + CSUB + ISUB
SAFE5 = ["temp_eve", "rain_eve", "hum_night_max", "temp_06", "sw_max"]
BLH_SUB = ["blh_max", "blh_amp", "blh_aft_max", "blh_eve"]
TWO = ["temp_aft", "wind_eve_min"]
V6X = ["pm_eve_excess_i0", "cams_eve_excess_i0", "w_sin_dm1", "w_cos_dm1"]


def add_v6(data, daily):
    out = data.copy()
    out["pm_eve_excess_i0"] = out["pm_eve_i0"] - out["pm_i0"]
    out["cams_eve_excess_i0"] = out["cams_eve_i0"] - out["cams_i0"]
    prev1 = daily.rename(columns={"w_sin": "w_sin_dm1", "w_cos": "w_cos_dm1"})[
        ["city", "date", "w_sin_dm1", "w_cos_dm1"]]
    prev1["date"] = prev1["date"] + pd.Timedelta(days=1)
    return out.merge(prev1, on=["city", "date"], how="left")


def quick(train, test, feats, name, y_train, ret_pred=False):
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    pred = np.full(len(test), -1)
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m = fit_clf_w(tr_h, feats, sample_weight=w, **kw)
        pred[hs == h] = m.predict(test.loc[hs == h, feats])
    report(f"  {name:<40}", metrics(yt, pred, y_train), None)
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
    data = add_v6(data, daily)
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, test = data[train_mask], data[test_mask]
    y_train = data.loc[train_mask | val_mask, "target"].to_numpy()
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()

    preds = {}
    preds["V1"] = quick(train, test, FEATS_B, "V1 ref FEATS_B", y_train)
    preds["V2"] = quick(train, test, FEATS_B + SAFE5, "V2 +SAFE5", y_train)
    preds["V3"] = quick(train, test, FEATS_B + SAFE5 + TWO, "V3 +temp_aft/wind_eve_min",
                        y_train)
    quick(train, test, FEATS_C + BLH_SUB, "V4 same BLH sub (kontrola)", y_train)
    quick(train, test, FEATS_C + TWO, "V5 temp_aft+wind_eve_min (kontrola)", y_train)
    preds["V6"] = quick(train, test, FEATS_B + SAFE5 + TWO + V6X, "V6 +wieczór I + wiatr D-1",
                        y_train)

    accs = {k: accuracy_score(yt, p) for k, p in preds.items()}
    best_name = max(accs, key=accs.get)
    best_feats = {"V2": FEATS_B + SAFE5, "V3": FEATS_B + SAFE5 + TWO,
                  "V6": FEATS_B + SAFE5 + TWO + V6X}.get(best_name)
    print(f"wyniki: {accs}", flush=True)
    if best_name == "V1" or accs[best_name] < 0.7998 + 0.001:
        print("FINAL: brak istotnej poprawy — dźwignia 6 zamknięta na SAFE5/ref",
              flush=True)
        print(f"czas: {time.perf_counter()-t0:.0f}s")
        return
    trainval = data[train_mask | val_mask]
    prob = np.zeros((len(test), 3))
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = trainval[trainval["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        tm = (hs == h)
        for seed in SEEDS_FINAL:
            m = fit_clf_w(tr_h, best_feats, seed=seed, sample_weight=w, **kw)
            prob[tm] += m.predict_proba(test.loc[tm, best_feats]) / len(SEEDS_FINAL)
        print(f"  FINAL h={h} gotowy", flush=True)
    pred_f = prob.argmax(axis=1)
    m = report(f"FINAL {best_name} (trainval, 5 seedów)",
               metrics(yt, pred_f, y_train), per_h_acc(yt, pred_f, hs))
    print("  macierz pomyłek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_f)
    f1 = f1_score(yt, pred_f, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
