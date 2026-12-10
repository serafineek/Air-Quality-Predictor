"""Iteracja 3 — dobicie do >=80%: specjalisci per-horyzont + strojenie per-h + wagi recencyjne.

Baza: train_daily2.build_rows (cechy FULL2). Dodatki:
- anomalie wobec klimatologii (miasto,miesiac) z TRENINGU: pm_anom_i0, cams_anom_d,
- cechy epizodu w dniu wystawienia: dry_days_i0 (dni bez deszczu), pm_max3_i0, pm_haz5_i0,
- cams_trend = cams_pm(D) - cams_i0.
Strojenie PER HORYZONT na walidacji: mala siatka hiperparametrow x waga recencyjna
(polokres zaniku 3/2 lata / brak). Wybor blendu clf+ord tez na val.
FINAL: refit per-h na train+val, JEDNA ewaluacja na teescie 2024.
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
                          WEATHER, add_debias, build_rows, classify, fit_ordinal,
                          metrics, ordinal_proba, per_h_acc, polish_holidays, report, split)

RANDOM_STATE = 42
DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext2.csv")
HORIZONS = (1, 2, 3, 4, 5)
SEEDS_FINAL = (42, 7, 2024)  # seed bagging w modelu finalnym


def add_episode_features(data, daily):
    """Cechy dnia wystawienia I: sucha seria, maksimum 3 dni, liczba dni >35 w ost. 5."""
    frames = []
    for city, g in daily.groupby("city"):
        g = g.sort_values("date").drop_duplicates("date").set_index("date")
        full = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full)
        g.index.name = "date"
        pm = g["pm2_5"]
        dry = (g["rain"].fillna(0) < 0.5).astype(int)
        dry_days = dry.groupby((dry != dry.shift()).cumsum()).cumcount() + 1
        dry_days = dry_days.where(dry == 1, 0)
        f = pd.DataFrame({
            "city": city, "issue_date": g.index,
            "dry_days_i0": dry_days.to_numpy(dtype=float),
            "pm_max3_i0": pm.rolling(3, min_periods=1).max().to_numpy(),
            "pm_haz5_i0": pm.gt(35).rolling(5, min_periods=1).sum().to_numpy(),
        })
        frames.append(f)
    ep = pd.concat(frames, ignore_index=True)
    data = data.copy()
    data["issue_date"] = data["date"] - pd.to_timedelta(data["h"], unit="D")
    return data.merge(ep, on=["city", "issue_date"], how="left")


def add_anomalies(data, fit_mask):
    """Anomalie wobec klimatologii (miasto,miesiac) liczonej wylacznie na fit_mask."""
    fit = data.loc[fit_mask]
    clim_pm = fit.groupby(["city", "month"])["pm_i0"].mean().rename("clim_pm")
    clim_cams = fit.groupby(["city", "month"])["cams_pm"].mean().rename("clim_cams")
    data = data.merge(clim_pm, on=["city", "month"], how="left")
    data = data.merge(clim_cams, on=["city", "month"], how="left")
    data["pm_anom_i0"] = data["pm_i0"] - data["clim_pm"]
    data["cams_anom_d"] = data["cams_pm"] - data["clim_cams"]
    return data.drop(columns=["clim_pm", "clim_cams"])


def fit_clf_w(train, feats, seed=RANDOM_STATE, sample_weight=None, **kw):
    params = dict(n_estimators=1400, learning_rate=0.035, num_leaves=47,
                  colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
                  min_child_samples=40, class_weight="balanced",
                  n_jobs=-1, random_state=seed, verbose=-1)
    params.update(kw)
    model = LGBMClassifier(**params)
    model.fit(train[feats], train["target"], sample_weight=sample_weight)
    return model


def recency_weights(dates, halflife_years, ref=pd.Timestamp("2024-01-01")):
    age_y = (ref - dates).dt.days / 365.25
    return 0.5 ** (age_y / halflife_years)


GRID = [
    dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40),
    dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30),
]
HALFLIVES = [None, 3.0, 2.0]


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
    FEATS_H = [f for f in FULL3 if f != "h"]

    # referencja: pooled z nowymi cechami
    model = fit_clf_w(train, FULL3)
    pred = model.predict(test[FULL3])
    report("LGBM-clf FULL3 pooled (ref.)", metrics(yt, pred, y_train),
           per_h_acc(yt, pred, hs))

    # ---- strojenie per horyzont na val ----
    best_cfg = {}
    for h in HORIZONS:
        tr_h = train[train["h"] == h]
        v_h = val[val["h"] == h]
        best_acc, best = -1, None
        for kw in GRID:
            for hl in HALFLIVES:
                w = recency_weights(tr_h["date"], hl) if hl else None
                m = fit_clf_w(tr_h, FEATS_H, sample_weight=w, **kw)
                acc = accuracy_score(v_h["target"], m.predict(v_h[FEATS_H]))
                if acc > best_acc:
                    best_acc, best = acc, (kw, hl)
        best_cfg[h] = best
        print(f"  h={h}: val acc={best_acc:.4f} cfg={best[0]} halflife={best[1]}",
              flush=True)

    # specjalisci (train-only, najlepsze konfiguracje) -> szybki rzut na test
    pred_spec = np.full(len(test), -1)
    for h in HORIZONS:
        kw, hl = best_cfg[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m = fit_clf_w(tr_h, FEATS_H, sample_weight=w, **kw)
        pred_spec[hs == h] = m.predict(test.loc[hs == h, FEATS_H])
    report("specjalisci per-h strojeni (train)", metrics(yt, pred_spec, y_train),
           per_h_acc(yt, pred_spec, hs))

    # ---- FINAL: refit per-h na train+val z seed baggingiem, jedna ewaluacja na teescie ----
    trainval = data[train_mask | val_mask]
    prob_final = np.zeros((len(test), 3))
    for h in HORIZONS:
        kw, hl = best_cfg[h]
        tr_h = trainval[trainval["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        tm = (hs == h)
        for seed in SEEDS_FINAL:
            m = fit_clf_w(tr_h, FEATS_H, seed=seed, sample_weight=w, **kw)
            prob_final[tm] += m.predict_proba(test.loc[tm, FEATS_H]) / len(SEEDS_FINAL)
        print(f"  FINAL h={h} zrefitowany (trainval, {len(SEEDS_FINAL)} seedy)", flush=True)
    pred_final = prob_final.argmax(axis=1)
    m = report("FINAL specjalisci trainval + seed bagging", metrics(yt, pred_final, y_train),
               per_h_acc(yt, pred_final, hs))
    print("  macierz pomylek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_final)
    f1 = f1_score(yt, pred_final, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
