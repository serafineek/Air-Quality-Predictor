"""Pakiet produkcyjny — zestaw V3_NO2 (zwycięzca walidacji Q4-2023 w train_daily_final_fast).

Douczenie na pełnym zakresie 2016–2024 po ewaluacji. Test 2024 (jeden pomiar, 5 seedów):
acc=0,8024, bal=0,7700, F1=0,7591 — protokół train<=2023-09, val Q4-2023, test 2024.
"""
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, "/tmp")
from train_daily2 import add_debias, build_rows
from train_daily3 import add_anomalies, add_episode_features, fit_clf_w, recency_weights
from train_daily5 import add_path_features
from train_daily8 import add_subdaily
from train_daily8c import SAFE5, TWO, add_v6
from train_daily12 import NO2SUB, add_no2sub
from train_daily_common import FEATS_V3

DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext3.csv")
OUT = "/app/data/models/daily_ensemble.joblib"
SEEDS = (42, 7, 2024, 13, 777)
HORIZONS = (1, 2, 3, 4, 5)
BEST_CFG = {
    1: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), 2.0),
    2: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), None),
    3: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), 2.0),
    4: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
    5: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
}
FEATS = FEATS_V3 + NO2SUB


def main():
    t0 = time.perf_counter()
    daily = pd.read_csv(DATA, parse_dates=["date"])
    data = build_rows(daily).dropna(subset=["target"]).reset_index(drop=True)
    all_mask = pd.Series(True, index=data.index)
    data = add_debias(data, all_mask)
    data = add_anomalies(data, all_mask)
    data = add_episode_features(data, daily)
    data["cams_trend"] = data["cams_pm"] - data["cams_i0"]
    data = add_path_features(data, daily)
    data["cams_gap_d"] = data["cams_pm"] - data["oth_cams_d"]
    data = add_subdaily(data, daily)
    data = add_v6(data, daily)
    data = add_no2sub(data, daily)
    data = data.reset_index(drop=True)
    print(f"wiersze: {data.shape}  cechy: {len(FEATS)}", flush=True)

    models = {}
    for h in HORIZONS:
        kw, hl = BEST_CFG[h]
        tr_h = data[data["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        seeds = []
        for seed in SEEDS:
            m = fit_clf_w(tr_h, FEATS, seed=seed, sample_weight=w, **kw)
            seeds.append(m)
        models[h] = seeds
        pred = np.mean([m.predict_proba(tr_h[FEATS]) for m in seeds], axis=0).argmax(axis=1)
        print(f"  h={h}: n={len(tr_h)} train-acc={ (pred==tr_h['target']).mean():.3f}", flush=True)

    fit = data[data["pm_i0"].notna()]
    tables = {
        "bias_cm": fit.groupby(["city", "month"])["cams_err_i0"].mean().to_dict(),
        "bias_all": float(fit["cams_err_i0"].mean()),
        "clim_pm": fit.groupby(["city", "month"])["pm_i0"].mean().to_dict(),
        "clim_pm_all": float(fit["pm_i0"].mean()),
        "clim_cams": fit.groupby(["city", "month"])["cams_pm"].mean().to_dict(),
        "clim_cams_all": float(fit["cams_pm"].mean()),
    }
    city_coords = {c: (float(g["lat"].dropna().iloc[0]), float(g["lon"].dropna().iloc[0]))
                   for c, g in daily.groupby("city")}
    medians = data[FEATS].median().fillna(0.0).to_dict()

    bundle = {
        "models": models,
        "features": FEATS,
        "medians": {k: float(v) for k, v in medians.items()},
        "tables": tables,
        "city_coords": city_coords,
        "meta": {
            "trained_through": str(data["date"].max().date()),
            "cities": sorted(city_coords),
            "horizons": list(HORIZONS),
            "seeds": list(SEEDS),
            "feature_set": "V3_NO2_subdaily",
            "test_2024_accuracy": 0.8024,
            "test_2024_balanced_accuracy": 0.77,
            "test_2024_f1": 0.7591,
            "test_2024_per_h": {1: 0.833, 2: 0.808, 3: 0.796, 4: 0.784, 5: 0.791},
            "protocol": "train<=2023-09, val Q4-2023 wybór, test 2024 jeden pomiar",
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    joblib.dump(bundle, OUT)
    print(f"zapisano {OUT} ({os.path.getsize(OUT)/1e6:.1f} MB, {time.perf_counter()-t0:.0f}s)")


if __name__ == "__main__":
    main()