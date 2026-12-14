"""Wspólny pipeline danych dla iteracji misji 85% (V3 + ext3)."""
import os
import sys

import pandas as pd

sys.path.insert(0, "/tmp")
from train_daily2 import add_debias, build_rows, split
from train_daily3 import add_anomalies, add_episode_features
from train_daily5 import add_path_features
from train_daily8 import add_subdaily
from train_daily8c import SAFE5, TWO, add_v6

DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext3.csv")
from train_daily8 import CSUB, ISUB  # noqa: E402
from train_daily2 import DEBIAS, V2_FULL  # noqa: E402
from train_daily8 import PATH, LITE  # noqa: E402

EXTRA = ["pm_anom_i0", "cams_anom_d", "dry_days_i0", "pm_max3_i0", "pm_haz5_i0", "cams_trend"]
FEATS_C = [f for f in V2_FULL + DEBIAS + EXTRA + PATH + LITE if f != "h"]
FEATS_V3 = FEATS_C + CSUB + ISUB + SAFE5 + TWO
SPATIAL_PM = [
    "oth_pm_mean_i0", "oth_pm_max_i0", "oth_pm_min_i0", "oth_pm_haz_i0",
    "pm_regional_gap_i0", "upwind_pm_i0", "upwind_cams_d",
]


def classify_pm(v):
    import numpy as np
    return np.where(v <= 15, 0, np.where(v <= 35, 1, 2)).astype(int)


def load_prepared():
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
    return data, daily, train_mask, val_mask, test_mask


def add_spatial_lags(data, daily):
    """Średnia PM innych miast w dobach I-1, I-2."""
    pm_frame = pd.DataFrame({
        c: g.sort_values("date").drop_duplicates("date").set_index("date")["pm2_5"]
        for c, g in daily.groupby("city")
    })
    frames = []
    for city, g in daily.groupby("city"):
        g = g.sort_values("date").reset_index(drop=True)
        others = [c for c in pm_frame.columns if c != city]
        oth = pm_frame[others]
        frames.append(pd.DataFrame({
            "city": city, "issue_date": g["date"],
            "oth_pm_mean_i1": oth.shift(1).mean(axis=1).reindex(g["date"]).to_numpy(),
            "oth_pm_mean_i2": oth.shift(2).mean(axis=1).reindex(g["date"]).to_numpy(),
        }))
    ex = pd.concat(frames, ignore_index=True)
    out = data.copy()
    out["issue_date"] = out["date"] - pd.to_timedelta(out["h"], unit="D")
    return out.merge(ex, on=["city", "issue_date"], how="left")


def add_heating_issue(data, daily):
    frames = []
    for city, g in daily.groupby("city"):
        g = g.sort_values("date").reset_index(drop=True)
        tmin = g["temp_min"]
        frost = (tmin < 0).astype(float)
        spell, cs = [], 0
        for v in frost:
            cs = (cs + 1) * int(v) if v else 0
            spell.append(cs)
        frames.append(pd.DataFrame({
            "city": city, "issue_date": g["date"],
            "cold_spell_i0": spell,
            "frost_days7_i0": frost.rolling(7, min_periods=1).sum(),
            "freeze_intensity_i0": (-tmin).clip(lower=0).rolling(3, min_periods=1).mean(),
        }))
    ex = pd.concat(frames, ignore_index=True)
    out = data.copy()
    out["issue_date"] = out["date"] - pd.to_timedelta(out["h"], unit="D")
    return out.merge(ex, on=["city", "issue_date"], how="left")


HEATING = ["cold_spell_i0", "frost_days7_i0", "freeze_intensity_i0"]
SPATIAL_EXTRA = ["oth_pm_mean_i1", "oth_pm_mean_i2"]