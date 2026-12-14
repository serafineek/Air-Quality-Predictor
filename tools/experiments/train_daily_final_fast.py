"""Wybór na walidacji Q4-2023 (1 seed); test 2024 — jeden pomiar (5 seedów).

Szybsza wersja train_daily_final.py — ten sam protokół, bez wielokrotnego
trenowania na val.
"""
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

sys.path.insert(0, "/tmp")
from train_daily2 import metrics, per_h_acc, report, split
from train_daily3 import fit_clf_w, recency_weights
from train_daily8 import HORIZONS
from train_daily12 import NO2SUB, add_no2sub
from train_daily_common import (
    FEATS_V3, HEATING, SPATIAL_EXTRA, SPATIAL_PM, load_prepared,
    add_heating_issue, add_spatial_lags,
)

SEEDS_FINAL = (42, 7, 2024, 13, 777)
CFG8 = {
    1: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), 2.0),
    2: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), None),
    3: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), 2.0),
    4: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
    5: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
}


def predict_split(train, df, feats):
    pred = np.full(len(df), -1)
    hs = df["h"].to_numpy()
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m = fit_clf_w(tr_h, feats, sample_weight=w, **kw)
        pred[hs == h] = m.predict(df.loc[hs == h, feats])
    return pred


def predict_final(trainval, test, feats):
    yt = test["target"].to_numpy()
    hs = test["h"].to_numpy()
    prob = np.zeros((len(test), 3))
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = trainval[trainval["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        tm = hs == h
        for seed in SEEDS_FINAL:
            m = fit_clf_w(tr_h, feats, seed=seed, sample_weight=w, **kw)
            prob[tm] += m.predict_proba(test.loc[tm, feats]) / len(SEEDS_FINAL)
    return prob.argmax(axis=1)


def main():
    t0 = time.perf_counter()
    data, daily, train_mask, val_mask, test_mask = load_prepared()
    data = add_spatial_lags(data, daily)
    data = add_heating_issue(data, daily)
    data = add_no2sub(data, daily)
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, val, test = data[train_mask], data[val_mask], data[test_mask]
    yv = val["target"].to_numpy()
    y_trainval = data.loc[train_mask | val_mask, "target"].to_numpy()

    candidates = {
        "V3": FEATS_V3,
        "V3_NO2": FEATS_V3 + NO2SUB,
        "V3_spatial": FEATS_V3 + SPATIAL_PM + SPATIAL_EXTRA,
        "V3_heating": FEATS_V3 + HEATING,
    }
    print("=== WALIDACJA (1 seed, wybór) ===", flush=True)
    best_name, best_acc, best_feats = "V3", -1.0, FEATS_V3
    for name, feats in candidates.items():
        acc = accuracy_score(yv, predict_split(train, val, feats))
        print(f"  {name}: val acc={acc:.4f}", flush=True)
        if acc > best_acc:
            best_acc, best_name, best_feats = acc, name, feats
    print(f"WYBOR: {best_name} val={best_acc:.4f}", flush=True)

    trainval = data[train_mask | val_mask]
    pred = predict_final(trainval, test, best_feats)
    yt = test["target"].to_numpy()
    hs = test["h"].to_numpy()
    m = report(f"TEST 2024 {best_name} (trainval, 5 seedów)", metrics(yt, pred, y_trainval),
               per_h_acc(yt, pred, hs))
    print("  macierz:\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred)
    f1 = f1_score(yt, pred, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()