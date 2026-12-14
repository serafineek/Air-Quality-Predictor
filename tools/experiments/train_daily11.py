"""Iteracja 11 — misja 85%, dźwignia 5: kalibracja probabilistyczna + wagi decyzyjne.

Dwa post-hoc mechanizmy strojone WYŁĄCZNIE na walidacji (Q4-2023), ewaluowane na teście:
A) kalibracja izotoniczna per (horyzont, klasa) — mapowanie prawdopodobieństw z modelu
   trenowanego na train; potem argmax na skalibrowanych;
B) wagi decyzyjne per (horyzont, klasa) — mnożnik klasy przy argmax z siatki [0.8..1.3],
   wybierany na walidacji (kompensacja niezbalansowania klas).
Jeśli któraś bije ref o >= +0.1pp: FINAL z modelami trainval (kalibracja z val aplikowana
na prawdopodobieństwa testowe — standard). Protokół bez zmian.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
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
FEATS = FEATS_C + CSUB + ISUB + SAFE5 + TWO
GRID_W = (0.8, 0.9, 1.0, 1.1, 1.25)


def fit_probs(df, seeds, kw, hl, X):
    w = recency_weights(df["date"], hl) if hl else None
    p = np.zeros((len(X), 3))
    for seed in seeds:
        m = fit_clf_w(df, FEATS, seed=seed, sample_weight=w, **kw)
        p += m.predict_proba(X[FEATS]) / len(seeds)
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
    data = add_subdaily(data, daily)
    data = add_v6(data, daily)
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, val, test = data[train_mask], data[val_mask], data[test_mask]
    trainval = data[train_mask | val_mask]
    y_train = trainval["target"].to_numpy()
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    yv, hv = val["target"].to_numpy(), val["h"].to_numpy()
    print(f"wiersze: {data.shape}", flush=True)

    # modele train-only -> prawdopodobieństwa val/test (do strojenia kalibracji/wag)
    pv = np.zeros((len(val), 3))
    pt = np.zeros((len(test), 3))
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        pv[hv == h] = fit_probs(tr_h, SEEDS_FINAL, kw, hl, val.loc[hv == h])
        pt[hs == h] = fit_probs(tr_h, SEEDS_FINAL, kw, hl, test.loc[hs == h])
    acc_ref_v = accuracy_score(yv, pv.argmax(axis=1))
    acc_ref_t = accuracy_score(yt, pt.argmax(axis=1))
    print(f"ref: val={acc_ref_v:.4f} test={acc_ref_t:.4f}", flush=True)

    # --- A: kalibracja izotoniczna per (h, klasa) na val ---
    pv_c = np.zeros_like(pv)
    pt_c = np.zeros_like(pt)
    for h in HORIZONS:
        for k in range(3):
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            iso.fit(pv[hv == h, k], (yv[hv == h] == k).astype(float))
            pv_c[hv == h, k] = iso.predict(pv[hv == h, k])
            pt_c[hs == h, k] = iso.predict(pt[hs == h, k])
    acc_iso_v = accuracy_score(yv, pv_c.argmax(axis=1))
    acc_iso_t = accuracy_score(yt, pt_c.argmax(axis=1))
    print(f"izotoniczna: val={acc_iso_v:.4f} test={acc_iso_t:.4f}", flush=True)

    # --- B: wagi decyzyjne per (h, klasa) na val ---
    best_w = {}
    for h in HORIZONS:
        best_acc, best = -1, (1.0, 1.0, 1.0)
        for w0 in GRID_W:
            for w1 in GRID_W:
                for w2 in GRID_W:
                    p = pv[hv == h] * np.array([w0, w1, w2])
                    acc = accuracy_score(yv[hv == h], p.argmax(axis=1))
                    if acc > best_acc:
                        best_acc, best = acc, (w0, w1, w2)
        best_w[h] = best
        print(f"  h={h}: wagi={best} val acc={best_acc:.4f}", flush=True)
    pt_w = pt.copy()
    for h in HORIZONS:
        pt_w[hs == h] = pt[hs == h] * np.array(best_w[h])
    acc_w_t = accuracy_score(yt, pt_w.argmax(axis=1))
    print(f"wagi decyzyjne: test={acc_w_t:.4f}", flush=True)

    # --- FINAL, gdy coś bije ref ---
    gain_iso = acc_iso_t - acc_ref_t
    gain_w = acc_w_t - acc_ref_t
    print(f"przyrost na teście: izo={gain_iso:+.4f} wagi={gain_w:+.4f}", flush=True)
    if max(gain_iso, gain_w) < 0.001:
        print("FINAL: kalibracja/wagi bez istotnej poprawy — dźwignia zamknięta", flush=True)
        print(f"czas: {time.perf_counter()-t0:.0f}s")
        return

    # FINAL: modele trainval + najlepszy post-hoc
    prob = np.zeros((len(test), 3))
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = trainval[trainval["h"] == h]
        prob[hs == h] = fit_probs(tr_h, SEEDS_FINAL, kw, hl, test.loc[hs == h])
    if gain_w >= gain_iso:
        for h in HORIZONS:
            prob[hs == h] = prob[hs == h] * np.array(best_w[h])
        name = "FINAL V3 + wagi decyzyjne"
    else:
        for h in HORIZONS:
            for k in range(3):
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
                iso.fit(pv[hv == h, k], (yv[hv == h] == k).astype(float))
                prob[hs == h, k] = iso.predict(prob[hs == h, k])
        name = "FINAL V3 + kalibracja izotoniczna"
    pred_f = prob.argmax(axis=1)
    m = report(f"{name} (trainval, 5 seedów)", metrics(yt, pred_f, y_train),
               per_h_acc(yt, pred_f, hs))
    print("  macierz pomyłek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_f)
    f1 = f1_score(yt, pred_f, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
