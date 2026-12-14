"""Przeszukiwanie reprezentacji godzinowej (walidacja Q4-2023) → jeden test 2024.

Sekwencja: L kroków × kanały (ERA5 + GIOŚ PM2.5 + SMA/EMA/trend) — bez zwijania doby.
Cel: klasa chwilowa PM2.5 w godzinie T+h (nowcast). Early stop na podzbiorze walidacji.
Wybór: najlepszy macro-F1 na walidacji.

Wynik: /tmp/exp_rnn_search.json + kopiuj do tools/experiments/results/

Uruchomienie:
  docker cp tools/experiments/exp_rnn_search.py airq2-backend:/tmp/
  docker exec airq2-backend python /tmp/exp_rnn_search.py
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

RANDOM_STATE = 42
VAL_START = pd.Timestamp("2023-10-01")
TEST_START = pd.Timestamp("2024-01-01")
TRAIN_BEFORE = pd.Timestamp("2023-10-01")

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

WEATHER_CH = [
    "temperature", "humidity", "wind_speed", "pressure", "wind_dir_sin", "wind_dir_cos",
    "precipitation", "cloud_cover", "boundary_layer_height", "shortwave_radiation",
]
BASE_PM = ["pm2_5_in"]
SMOOTH_CH = ["pm_sma3", "pm_sma7", "pm_sma14", "pm_ema7", "pm_ema14", "pm_trend3"]
TIME_CH = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
EXTRA_H = ["temperature", "humidity", "wind_speed", "wind_mean_24h", "heating_season"]


def classify(v):
    return np.where(v <= 15, 0, np.where(v <= 35, 1, 2)).astype(int)


def zone(t: pd.Timestamp) -> str:
    if t >= TEST_START:
        return "test"
    if t >= VAL_START:
        return "val"
    if t < TRAIN_BEFORE:
        return "train"
    return "skip"


def load_cities(path):
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    cities = {}
    for city, g in df.groupby("city"):
        g = g.sort_values("time").drop_duplicates("time").set_index("time")
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        g = g.reindex(full)
        for col in [
            "temperature", "humidity", "wind_speed", "pressure", "wind_direction",
            "precipitation", "cloud_cover", "boundary_layer_height", "shortwave_radiation", "pm2_5",
        ]:
            if col in g.columns:
                g[col] = g[col].interpolate(method="time", limit_direction="both")
                g[col] = g[col].fillna(g[col].median()).fillna(0.0)
        g["pm2_5_in"] = g["pm2_5"].interpolate(method="time", limit_direction="both")
        g["pm2_5_in"] = g["pm2_5_in"].fillna(g["pm2_5"].median())
        pm = g["pm2_5_in"]
        g["pm_sma3"] = pm.rolling(3, min_periods=1).mean()
        g["pm_sma7"] = pm.rolling(7, min_periods=1).mean()
        g["pm_sma14"] = pm.rolling(14, min_periods=1).mean()
        g["pm_ema7"] = pm.ewm(span=7, adjust=False).mean()
        g["pm_ema14"] = pm.ewm(span=14, adjust=False).mean()
        g["pm_trend3"] = np.sign(pm - pm.shift(3)).fillna(0.0)
        wd = np.deg2rad(g["wind_direction"].to_numpy(dtype=float))
        g["wind_dir_sin"], g["wind_dir_cos"] = np.sin(wd), np.cos(wd)
        hour = g.index.hour.to_numpy(dtype=float)
        doy = g.index.dayofyear.to_numpy(dtype=float)
        g["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        g["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        g["doy_sin"] = np.sin(2 * np.pi * doy / 366)
        g["doy_cos"] = np.cos(2 * np.pi * doy / 366)
        g["heating_season"] = pd.Series(g.index.month, index=g.index).isin(
            [10, 11, 12, 1, 2, 3]).astype(float)
        g["wind_mean_24h"] = g["wind_speed"].rolling(24, min_periods=1).mean()
        cities[city] = g.reset_index().rename(columns={"index": "time"})
    return cities


def build_samples(cities, L, h, city_names):
    ch = WEATHER_CH + BASE_PM + SMOOTH_CH + TIME_CH
    mats, extras, ycls, times, pers = {}, {}, {}, {}, {}
    train_i, val_i, test_i = [], [], []
    for ci, city in enumerate(city_names):
        g = cities[city]
        onehot = np.zeros((len(g), len(city_names)), np.float32)
        onehot[:, ci] = 1.0
        mat = np.concatenate([g[ch].to_numpy(np.float32), onehot], axis=1)
        mats[ci] = mat
        extras[ci] = g[EXTRA_H].to_numpy(np.float32)
        ycls[ci] = classify(g["pm2_5"].to_numpy())
        ycls[ci][g["pm2_5"].isna().to_numpy()] = -1
        times[ci] = g["time"].to_numpy()
        pers[ci] = classify(g["pm2_5"].shift(h).to_numpy())
        for start in range(0, len(g) - L - h):
            tidx = start + L - 1 + h
            if ycls[ci][tidx] < 0:
                continue
            t_target = pd.Timestamp(times[ci][tidx])
            z = zone(t_target)
            if z == "skip":
                continue
            rec = (ci, start, tidx)
            if z == "train":
                train_i.append(rec)
            elif z == "val":
                val_i.append(rec)
            else:
                test_i.append(rec)
    return mats, extras, ycls, pers, train_i, val_i, test_i


class DS(Dataset):
    def __init__(self, mats, extras, index, ycls, L):
        self.mats, self.extras, self.index, self.ycls, self.L = mats, extras, index, ycls, L

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ci, s, t = self.index[i]
        return (
            torch.from_numpy(self.mats[ci][s : s + self.L]),
            torch.from_numpy(self.extras[ci][t]),
            int(self.ycls[ci][t]),
        )


class Net(nn.Module):
    def __init__(self, kind, n_in, n_ex, hidden=64):
        super().__init__()
        R = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = R(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_ex, 32), nn.ReLU(), nn.Dropout(0.15), nn.Linear(32, 3))

    def forward(self, x, ex):
        o, _ = self.rnn(x)
        return self.head(torch.cat([o[:, -1], ex], dim=1))


def scale_train(mats, extras, index, L):
    rows = np.concatenate([mats[ci][s : s + L] for ci, s, _ in index[:: max(1, len(index) // 12000)]])
    mu, sd = rows.mean(0, keepdims=True), rows.std(0, keepdims=True) + 1e-6
    for ci in mats:
        mats[ci] = ((mats[ci] - mu) / sd).astype(np.float32)
    ex = np.concatenate([extras[ci][t] for ci, _, t in index[:: max(1, len(index) // 12000)]])
    emu, esd = ex.mean(0, keepdims=True), ex.std(0, keepdims=True) + 1e-6
    for ci in extras:
        extras[ci] = ((extras[ci] - emu) / esd).astype(np.float32)


def run_config(cities, city_names, L, h, kind, epochs, patience, class_w, report_test=True):
    mats, extras, ycls, pers, tr, va, te = build_samples(cities, L, h, city_names)
    if len(va) < 500 or len(te) < 500:
        return None
    scale_train(mats, extras, tr, L)
    va_s = sorted(va, key=lambda x: x[2])
    n_val = max(400, int(0.12 * len(tr)))
    tr_fit = sorted(tr, key=lambda x: x[2])[:-n_val]
    tr_val = sorted(tr, key=lambda x: x[2])[-n_val:]
    val_use = va_s + tr_val

    def loader(idx, shuf):
        return DataLoader(DS(mats, extras, idx, ycls, L), 256, shuffle=shuf, drop_last=shuf)

    model = Net(kind, mats[0].shape[1], len(EXTRA_H))
    opt = torch.optim.Adam(model.parameters(), lr=8e-4)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_w, dtype=torch.float32))

    def eval_idx(index):
        model.eval()
        yt, yp = [], []
        with torch.no_grad():
            for ci, s, t in index:
                seq = torch.from_numpy(mats[ci][s : s + L]).unsqueeze(0)
                ex = torch.from_numpy(extras[ci][t]).unsqueeze(0)
                yp.append(model(seq, ex).argmax(1).item())
                yt.append(ycls[ci][t])
        return np.array(yt), np.array(yp)

    best_f1, state, wait = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for seq, ex, y in loader(tr_fit, True):
            opt.zero_grad()
            loss_fn(model(seq, ex), y).backward()
            opt.step()
        yv, pv = eval_idx(val_use)
        f1 = f1_score(yv, pv, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, state, wait = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    if state:
        model.load_state_dict(state)
    out = {"L": L, "h": h, "kind": kind, "val_f1": float(best_f1)}
    if report_test and te:
        yt, pt = eval_idx(te)
        pp = np.array([pers[ci][t] for ci, _, t in te])
        out.update({
            "test_acc": float(accuracy_score(yt, pt)),
            "test_bal": float(balanced_accuracy_score(yt, pt)),
            "test_f1": float(f1_score(yt, pt, average="macro", zero_division=0)),
            "persist_acc": float(accuracy_score(yt, pp)),
            "confusion": confusion_matrix(yt, pt, labels=[0, 1, 2]).tolist(),
            "n_test": len(te),
        })
    return out


def main():
    t0 = time.perf_counter()
    path = os.getenv("CSV_PATH", "/app/data/extended_training.csv")
    cities = load_cities(path)
    city_names = sorted(cities)
    y_all = []
    for g in cities.values():
        m = g["time"] < VAL_START
        y_all.append(classify(g.loc[m, "pm2_5"].to_numpy()))
    y = np.concatenate(y_all)
    cw = (len(y) / (3 * np.bincount(y, minlength=3))).tolist()

    grid = []
    for L in (48, 72, 96):
        for kind in ("lstm", "gru"):
            for h in (1, 3):
                grid.append((L, h, kind))

    print(f"siatka walidacyjna: {len(grid)} konfiguracji", flush=True)
    val_results = []
    for L, h, kind in grid:
        r = run_config(cities, city_names, L, h, kind, epochs=10, patience=2,
                       class_w=cw, report_test=False)
        if r:
            val_results.append(r)
            print(f"  L={L} h={h} {kind}: val_f1={r['val_f1']:.4f}", flush=True)

    # wybór wyłącznie po val_f1
    best_cfg = max(val_results, key=lambda x: x["val_f1"])
    print("WYBOR (val_f1):", best_cfg, flush=True)

    # jeden dłuższy trening zwycięzcy → test
    final = run_config(
        cities, city_names, best_cfg["L"], best_cfg["h"], best_cfg["kind"],
        epochs=16, patience=4, class_w=cw,
    )
    out = {
        "protocol": "train<2023-10-01, val=2023-Q4, test>=2024-01-01",
        "grid_val_only": val_results,
        "selected": best_cfg,
        "final_test": final,
        "reference_persistence": final["persist_acc"] if final else None,
        "note": "90% dotyczy nowcastu godzinowego; prognoza 5-dniowa dobowa ~80% (LightGBM V3)",
    }
    with open("/tmp/exp_rnn_search.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps(final, indent=2))
    print(f"zapisano /tmp/exp_rnn_search.json ({time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()