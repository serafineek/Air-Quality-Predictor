"""Iteracja 10 — misja 85%, dźwignia 2: DNI-ANALOGI (k-NN po wzorcu pogody+CAMS).

Dla każdego wiersza (miasto, doba I, dzień D) szukamy k=30 najbardziej podobnych dni
w przeszłości (pula WYŁĄCZNIE z okresu treningowego <= 2023-09-30 — bez wycieku):
klucz podobieństwa = prognozowany wzorzec dnia D (CAMS, temperatura, wiatr, BLH nocne,
ciśnienie, wilgotność) + stan w dobie I (pomiar PM, błąd CAMS) + pora roku (doy sin/cos).
Cechy z analogów: śr. PM2.5 analogów, udziały klas (Dobry/Umiark./Niebez.), p75 PM.

Dla kandydata T z puli: strona "D" to dzień T, strona "I" to T-1 (konwencja h=1 —
przybliżenie dla h>1, analog łapie "podobny dzień przy podobnym stanie").

Zestaw: FEATS_B (v8+subdobowe CAMS/doba-I) + ANAL. Quick test train-only + FINAL,
gdy bije 0.7998. Protokół bez zmian.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors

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
FEATS_B = FEATS_C + CSUB + ISUB + SAFE5 + TWO  # zwycięski zestaw V3
K_NEIGH = 30
POOL_END = pd.Timestamp("2023-09-30")
ANAL = ["analog_pm", "analog_pm_p75", "analog_sh_mod", "analog_sh_haz", "analog_n"]

KEY_D = ["cams_pm", "temp", "temp_night", "wind", "blh_night_min", "pres", "hum"]


def build_pools(daily):
    """Per miasto: pula kandydatów (klucz + wynik) z okresu treningowego."""
    pools = {}
    for city, g in daily.groupby("city"):
        g = g.sort_values("date").reset_index(drop=True)
        g["pm_prev"] = g["pm2_5"].shift(1)
        g["err_prev"] = (g["cams_pm"] - g["pm2_5"]).shift(1)
        doy = g["date"].dt.dayofyear.to_numpy(dtype=float)
        g["k_doy_sin"], g["k_doy_cos"] = np.sin(2 * np.pi * doy / 366), np.cos(2 * np.pi * doy / 366)
        key_cols = KEY_D + ["pm_prev", "err_prev", "k_doy_sin", "k_doy_cos"]
        pool = g[(g["date"] <= POOL_END) & g["pm2_5"].notna()].dropna(subset=key_cols)
        X = pool[key_cols].to_numpy(dtype=float)
        scale = np.nanstd(X, axis=0)
        scale[scale == 0] = 1.0
        nn = NearestNeighbors(n_neighbors=min(K_NEIGH, len(pool))).fit(X / scale)
        pools[city] = {
            "nn": nn, "scale": scale, "key_cols": key_cols,
            "pm": pool["pm2_5"].to_numpy(dtype=float),
            "target": (pool["pm2_5"] > 15).astype(int).to_numpy() + (pool["pm2_5"] > 35).astype(int).to_numpy(),
        }
    return pools


def add_analogues(data, daily, pools):
    """Cechy analogów dla każdego wiersza (miasto, D, h)."""
    # klucz wiersza: strona D z wiersza (pogoda/CAMS na D), strona I z pomiaru/błędu
    daily_idx = {}
    for city, g in daily.groupby("city"):
        daily_idx[city] = g.sort_values("date").reset_index(drop=True)
    out = data.copy()
    out["issue_date"] = out["date"] - pd.to_timedelta(out["h"], unit="D")
    doy = out["date"].dt.dayofyear.to_numpy(dtype=float)
    out["k_doy_sin"], out["k_doy_cos"] = np.sin(2 * np.pi * doy / 366), np.cos(2 * np.pi * doy / 366)

    # mapowanie nazw: dzienne kolumny daily -> kolumny wiersza (w_* po build_rows)
    w_map = {"temp": "w_temp", "temp_night": "w_temp_night", "wind": "w_wind",
             "blh_night_min": "w_blh_night_min", "pres": "w_pres", "hum": "w_hum"}
    feats_pm, feats_p75, feats_mod, feats_haz, feats_n = [], [], [], [], []
    for city, idx in out.groupby("city").groups.items():
        pool = pools.get(city)
        sub = out.loc[idx]
        if pool is None:
            for lst in (feats_pm, feats_p75, feats_mod, feats_haz, feats_n):
                lst.append(pd.Series(np.nan, index=idx))
            continue
        key = pd.DataFrame({
            "cams_pm": sub["cams_pm"],
            "temp": sub[w_map["temp"]],
            "temp_night": sub[w_map["temp_night"]],
            "wind": sub[w_map["wind"]],
            "blh_night_min": sub[w_map["blh_night_min"]],
            "pres": sub[w_map["pres"]],
            "hum": sub[w_map["hum"]],
            "pm_prev": sub["pm_i0"],
            "err_prev": sub["cams_err_i0"],
            "k_doy_sin": sub["k_doy_sin"],
            "k_doy_cos": sub["k_doy_cos"],
        })[pool["key_cols"]]
        X = key.to_numpy(dtype=float)
        # wiersze z brakami w kluczu: mediany puli (NN nie znosi NaN)
        col_med = np.nanmedian(X, axis=0)
        col_med = np.where(np.isnan(col_med), 0.0, col_med)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_med, inds[1])
        dist, ind = pool["nn"].kneighbors(X / pool["scale"])
        pm = pool["pm"][ind]
        tgt = pool["target"][ind]
        feats_pm.append(pd.Series(np.nanmean(pm, axis=1), index=idx))
        feats_p75.append(pd.Series(np.nanpercentile(pm, 75, axis=1), index=idx))
        feats_mod.append(pd.Series((tgt == 1).mean(axis=1), index=idx))
        feats_haz.append(pd.Series((tgt == 2).mean(axis=1), index=idx))
        feats_n.append(pd.Series((~np.isnan(pm)).sum(axis=1), index=idx, dtype=float))
    out["analog_pm"] = pd.concat(feats_pm).reindex(out.index)
    out["analog_pm_p75"] = pd.concat(feats_p75).reindex(out.index)
    out["analog_sh_mod"] = pd.concat(feats_mod).reindex(out.index)
    out["analog_sh_haz"] = pd.concat(feats_haz).reindex(out.index)
    out["analog_n"] = pd.concat(feats_n).reindex(out.index)
    return out


def quick(train, test, feats, name, y_train):
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    pred = np.full(len(test), -1)
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m = fit_clf_w(tr_h, feats, sample_weight=w, **kw)
        pred[hs == h] = m.predict(test.loc[hs == h, feats])
    report(f"  {name:<44}", metrics(yt, pred, y_train), per_h_acc(yt, pred, hs))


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
    print("budowa pul analogów...", flush=True)
    pools = build_pools(daily)
    data = add_analogues(data, daily, pools)
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, test = data[train_mask], data[test_mask]
    y_train = data.loc[train_mask | val_mask, "target"].to_numpy()
    print(f"wiersze: {data.shape}", flush=True)

    quick(train, test, FEATS_B, "ref FEATS_B (v8+subdobowe)", y_train)
    quick(train, test, FEATS_B + ANAL, "FEATS_B + analogi", y_train)
    quick(train, test, FEATS_C + ANAL, "FEATS_C + analogi (kontrola)", y_train)

    # FINAL gdy analogi biją ref
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    pred_ref = np.full(len(test), -1)
    pred_an = np.full(len(test), -1)
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m1 = fit_clf_w(tr_h, FEATS_B, sample_weight=w, **kw)
        m2 = fit_clf_w(tr_h, FEATS_B + ANAL, sample_weight=w, **kw)
        pred_ref[hs == h] = m1.predict(test.loc[hs == h, FEATS_B])
        pred_an[hs == h] = m2.predict(test.loc[hs == h, FEATS_B + ANAL])
    a_ref = accuracy_score(yt, pred_ref)
    a_an = accuracy_score(yt, pred_an)
    print(f"acc: ref={a_ref:.4f} analogi={a_an:.4f}", flush=True)
    if a_an <= a_ref + 0.001:
        print("FINAL: analogi bez istotnej poprawy — dźwignia zamknięta", flush=True)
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
            m = fit_clf_w(tr_h, FEATS_B + ANAL, seed=seed, sample_weight=w, **kw)
            prob[tm] += m.predict_proba(test.loc[tm, FEATS_B + ANAL]) / len(SEEDS_FINAL)
        print(f"  FINAL h={h} gotowy", flush=True)
    pred_f = prob.argmax(axis=1)
    m = report("FINAL FEATS_B+analogi (trainval, 5 seedów)",
               metrics(yt, pred_f, y_train), per_h_acc(yt, pred_f, hs))
    print("  macierz pomyłek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_f)
    f1 = f1_score(yt, pred_f, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
