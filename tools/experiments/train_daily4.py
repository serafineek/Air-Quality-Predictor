"""Iteracja 4 — finalne dobicie: specjalisci per-h na zbiorze 6-miastowym + blend z modelem pooled.

Wnioski z v6: 10 dodatkowych miast (same lata 2016-2021) rozmywa rozklad (test=2024,
czystszy) - specjalisci 0.7855 vs 0.7907 na 6 miastach. Wracamy do 6 miast.

Strojenie PER HORYZONT na walidacji:
- zestaw cech: A = FULL3 bez przestrzennych vs B = FULL3 (przestrzenne neutralne wczesniej),
- hiperparametry: 2 zwycieskie konfiguracje z v5/v6,
- waga recencyjna: brak vs polokres 2 lata,
- blend alpha * pooled + (1-alpha) * specjalista (pooled widzi 5x wiecej wierszy).
FINAL: refit per-h na train+val, seed bagging (3 seedy), jedna ewaluacja na teescie 2024.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, "/tmp")
from train_daily2 import (CAL, CAMS, CAMS_ERR, DEBIAS, GEO, HIST, SPATIAL, V2_FULL,
                          WEATHER, add_debias, build_rows, classify, metrics, per_h_acc,
                          report, split)
from train_daily3 import (add_anomalies, add_episode_features, fit_clf_w, recency_weights)

RANDOM_STATE = 42
DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext.csv")
HORIZONS = (1, 2, 3, 4, 5)
SEEDS_FINAL = (42, 7, 2024)

GRID_PARAMS = [
    dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40),
    dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30),
]
HALFLIVES = [None, 2.0]
FEAT_SETS = ("A", "B")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def main():
    t0 = time.perf_counter()
    daily = pd.read_csv(DATA, parse_dates=["date"])
    data = build_rows(daily).dropna(subset=["target"]).reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    data = add_debias(data, train_mask)
    data = add_anomalies(data, train_mask)
    data = add_episode_features(data, daily)
    data["cams_trend"] = data["cams_pm"] - data["cams_i0"]
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, val, test = data[train_mask], data[val_mask], data[test_mask]
    y_train = data.loc[train_mask | val_mask, "target"].to_numpy()
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    print(f"wiersze: {data.shape}  train={len(train)} val={len(val)} test={len(test)}",
          flush=True)

    EXTRA = ["pm_anom_i0", "cams_anom_d", "dry_days_i0", "pm_max3_i0", "pm_haz5_i0",
             "cams_trend"]
    FULL3 = V2_FULL + SPATIAL + DEBIAS + EXTRA
    FEATS = {
        "A": [f for f in V2_FULL + DEBIAS + EXTRA if f != "h"],
        "B": [f for f in FULL3 if f != "h"],
    }

    # ---- strojenie per horyzont na val ----
    best_cfg = {}
    for h in HORIZONS:
        tr_h = train[train["h"] == h]
        v_h = val[val["h"] == h]
        best_acc, best = -1, None
        for fs in FEAT_SETS:
            feats = FEATS[fs]
            for kw in GRID_PARAMS:
                for hl in HALFLIVES:
                    w = recency_weights(tr_h["date"], hl) if hl else None
                    m = fit_clf_w(tr_h, feats, sample_weight=w, **kw)
                    acc = accuracy_score(v_h["target"], m.predict(v_h[feats]))
                    if acc > best_acc:
                        best_acc, best = acc, (fs, kw, hl)
        best_cfg[h] = best
        print(f"  h={h}: val acc={best_acc:.4f} feats={best[0]} params={best[1]} hl={best[2]}",
              flush=True)

    # ---- blend z modelem pooled (z cecha h): alpha na val per h ----
    blend_cfg = {}
    prob_pooled_val = {}
    prob_pooled_test = {}
    prob_spec_val = {}
    prob_spec_test = {}
    for h in HORIZONS:
        fs, kw, hl = best_cfg[h]
        feats = FEATS[fs]
        tr_h = train[train["h"] == h]
        v_h = val[val["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m = fit_clf_w(tr_h, feats, sample_weight=w, **kw)
        prob_spec_val[h] = m.predict_proba(v_h[feats])
        prob_spec_test[h] = m.predict_proba(test.loc[hs == h, feats])

        pooled_feats = feats + ["h"]
        m_p = fit_clf_w(train, pooled_feats, sample_weight=None, **kw)
        prob_pooled_val[h] = m_p.predict_proba(v_h[pooled_feats])
        prob_pooled_test[h] = m_p.predict_proba(test.loc[hs == h, pooled_feats])

        yv = v_h["target"].to_numpy()
        best_a, best_acc = 0.0, -1
        for a in ALPHAS:
            p = a * prob_pooled_val[h] + (1 - a) * prob_spec_val[h]
            acc = accuracy_score(yv, p.argmax(axis=1))
            if acc > best_acc:
                best_acc, best_a = acc, a
        blend_cfg[h] = best_a
        print(f"  h={h}: blend alpha={best_a} (val acc={best_acc:.4f})", flush=True)

    pred_blend = np.full(len(test), -1)
    for h in HORIZONS:
        a = blend_cfg[h]
        p = a * prob_pooled_test[h] + (1 - a) * prob_spec_test[h]
        pred_blend[hs == h] = p.argmax(axis=1)
    report("specjalisci+blend (train)", metrics(yt, pred_blend, y_train),
           per_h_acc(yt, pred_blend, hs))

    # ---- FINAL: refit per-h na train+val, seed bagging, ewaluacja na teescie ----
    trainval = data[train_mask | val_mask]
    prob_final = np.zeros((len(test), 3))
    for h in HORIZONS:
        fs, kw, hl = best_cfg[h]
        a = blend_cfg[h]
        feats = FEATS[fs]
        tm = (hs == h)
        tr_h = trainval[trainval["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        for seed in SEEDS_FINAL:
            m = fit_clf_w(tr_h, feats, seed=seed, sample_weight=w, **kw)
            prob_final[tm] += (1 - a) * m.predict_proba(test.loc[tm, feats]) / len(SEEDS_FINAL)
            if a > 0:
                m_p = fit_clf_w(trainval, feats + ["h"], seed=seed, **kw)
                prob_final[tm] += a * m_p.predict_proba(test.loc[tm, feats + ["h"]]) / len(SEEDS_FINAL)
        print(f"  FINAL h={h} gotowy (feats={fs}, alpha={a})", flush=True)
    pred_final = prob_final.argmax(axis=1)
    m = report("FINAL v4 (trainval, blend, bagging)", metrics(yt, pred_final, y_train),
               per_h_acc(yt, pred_final, hs))
    print("  macierz pomylek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_final)
    f1 = f1_score(yt, pred_final, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
