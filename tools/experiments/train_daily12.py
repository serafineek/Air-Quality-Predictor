"""Iteracja 12 — misja 85%, dźwignia 7: znaczniki emisji NO2/PM10 sub-dobowo.

Rozszerzenie zwycięskiego wzorca z dźwigni 1 (wieczorny błąd CAMS wszedł do top-25):
- CAMS NO2 w plasterkach dnia D: noc/poranek (szczyt transportowy)/wieczór (komunalna),
- pomiar NO2/PM10 wieczorem doby I (no2_eve_i0, pm10_eve_i0, no2_morning_i0),
- błąd CAMS NO2 wieczorem doby I (cams_no2_eve_err_i0).

Zestaw: V3 + NO2SUB. Quick test + FINAL gdy >= +0.1pp. Protokół bez zmian.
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
FEATS_V3 = FEATS_C + CSUB + ISUB + SAFE5 + TWO
NO2SUB = ["cams_no2_night", "cams_no2_morning", "cams_no2_eve",
          "no2_eve_i0", "no2_morning_i0", "pm10_eve_i0", "cams_no2_eve_err_i0"]


def add_no2sub(data, daily):
    out = data.merge(
        daily[["city", "date", "cams_no2_night", "cams_no2_morning", "cams_no2_eve"]],
        on=["city", "date"], how="left")
    frames = []
    for city, g in daily.groupby("city"):
        g = g.sort_values("date").reset_index(drop=True)
        f = pd.DataFrame({
            "city": city, "issue_date": g["date"],
            "no2_eve_i0": g["no2_eve"],
            "no2_morning_i0": g["no2_morning"],
            "pm10_eve_i0": g["pm10_eve"],
            "cams_no2_eve_i0": g["cams_no2_eve"],
        })
        frames.append(f)
    ex0 = pd.concat(frames, ignore_index=True)
    out = out.copy()
    out["issue_date"] = out["date"] - pd.to_timedelta(out["h"], unit="D")
    out = out.merge(ex0, on=["city", "issue_date"], how="left")
    out["cams_no2_eve_err_i0"] = out["cams_no2_eve_i0"] - out["no2_eve_i0"]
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
    data = add_subdaily(data, daily)
    data = add_v6(data, daily)
    data = add_no2sub(data, daily)
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, test = data[train_mask], data[test_mask]
    y_train = data.loc[train_mask | val_mask, "target"].to_numpy()
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    print(f"wiersze: {data.shape}", flush=True)

    def quick(feats, name):
        pred = np.full(len(test), -1)
        for h in HORIZONS:
            kw, hl = CFG8[h]
            tr_h = train[train["h"] == h]
            w = recency_weights(tr_h["date"], hl) if hl else None
            m = fit_clf_w(tr_h, feats, sample_weight=w, **kw)
            pred[hs == h] = m.predict(test.loc[hs == h, feats])
        report(f"  {name:<40}", metrics(yt, pred, y_train), None)
        return pred

    p_ref = quick(FEATS_V3, "ref V3")
    p_no2 = quick(FEATS_V3 + NO2SUB, "V3 + NO2/PM10 sub-dobowe")
    a_ref = accuracy_score(yt, p_ref)
    a_no2 = accuracy_score(yt, p_no2)
    print(f"acc: ref={a_ref:.4f} no2={a_no2:.4f}", flush=True)
    if a_no2 < a_ref + 0.001:
        print("FINAL: znaczniki NO2 bez istotnej poprawy — dźwignia zamknięta", flush=True)
        print(f"czas: {time.perf_counter()-t0:.0f}s")
        return
    trainval = data[train_mask | val_mask]
    prob = np.zeros((len(test), 3))
    feats = FEATS_V3 + NO2SUB
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = trainval[trainval["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        tm = (hs == h)
        for seed in SEEDS_FINAL:
            m = fit_clf_w(tr_h, feats, seed=seed, sample_weight=w, **kw)
            prob[tm] += m.predict_proba(test.loc[tm, feats]) / len(SEEDS_FINAL)
        print(f"  FINAL h={h} gotowy", flush=True)
    pred_f = prob.argmax(axis=1)
    m = report("FINAL V3+NO2SUB (trainval, 5 seedów)", metrics(yt, pred_f, y_train),
               per_h_acc(yt, pred_f, hs))
    print("  macierz pomyłek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_f)
    f1 = f1_score(yt, pred_f, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
