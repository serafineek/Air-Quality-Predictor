"""Diagnostyka dźwigni 6: która kolumna WSUB psuje model (A padło z 0.79 do 0.58).

Warianty: A bez zdegenerowanych (inv_hour, calm_hours), pierwsza/druga połowa WSUB,
oraz pojedyncze kolumny podejrzane. Train-only, konfiguracje v8, protokół bez zmian.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/tmp")
from train_daily2 import (DEBIAS, V2_FULL, add_debias, build_rows, metrics, per_h_acc,
                          report, split)
from train_daily3 import add_anomalies, add_episode_features, fit_clf_w, recency_weights
from train_daily5 import add_path_features
from train_daily8 import (CFG8, EXTRA, PATH, LITE, FEATS_C, WSUB, HORIZONS, add_subdaily)

DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext3.csv")


def quick(train, test, feats, name, y_train):
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    pred = np.full(len(test), -1)
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m = fit_clf_w(tr_h, feats, sample_weight=w, **kw)
        pred[hs == h] = m.predict(test.loc[hs == h, feats])
    report(f"  {name:<38}", metrics(yt, pred, y_train), None)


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
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, test = data[train_mask], data[test_mask]
    y_train = data.loc[train_mask | val_mask, "target"].to_numpy()

    quick(train, test, FEATS_C, "ref FEATS_C", y_train)
    wsub_ok = [c for c in WSUB if c not in ("inv_hour", "calm_hours")]
    quick(train, test, FEATS_C + wsub_ok, "A1 bez zdegenerowanych", y_train)
    quick(train, test, FEATS_C + ["inv_hour", "calm_hours"], "A2 tylko zdegenerowane", y_train)
    quick(train, test, FEATS_C + WSUB, "A3 pelny WSUB (kontrola)", y_train)
    quick(train, test, FEATS_C + wsub_ok[:6], "A4 polowa 1", y_train)
    quick(train, test, FEATS_C + wsub_ok[6:], "A5 polowa 2", y_train)
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
