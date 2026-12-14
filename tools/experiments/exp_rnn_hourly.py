"""LSTM/GRU na GODZINOWYCH sekwencjach — obrona: nie spłaszczać do tabeli dobowej.

Tryby:
  quick — 2 miasta, skrócone epoki (dym)
  full  — 6 miast, nowcast h=1,3,24 oraz klasa ŚREDNIEJ DOBOWEJ za h=1..5 dni
          (prognoza wystawiana z ostatniej godziny doby I; cel = klasa doby I+h).

Protokuł:
  - Skalery i early stopping: wyłącznie na oknach treningowych / walidacji (Q4-2023
    w ramach fit chronologicznego; ostatnie 10% okien treningowych = val w exp_rnn).
  - Test: 2024 (ostatnie 365 dni w zbiorze), luka 7 dni przed cutoff.
  - Bez wycieku: sekwencja kończy się w chwili wydania prognozy; etykieta z przyszłości
    tylko w godzinach/docie celu.

Dane: hourly GIOŚ + ERA5 (+ PM2.5 jako kanał wejściowy), CSV jak w exp_rnn.
Wymaga: torch (CPU).

Uruchomienie: patrz tools/experiments/RNN-HOURLY.md
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

# reuse loaders/model z exp_rnn (ten sam katalog w /tmp)
sys.path.insert(0, "/tmp")
from exp_rnn import (  # noqa: E402
    EXTRA_FEATS,
    PM_CH,
    RNN,
    TIME_CH,
    WEATHER_CH,
    SeqData,
    classify,
    evaluate,
    load_city_frames,
)

RANDOM_STATE = 42
TEST_DAYS = 365
GAP_DAYS = 7
SEQ_LEN = int(os.getenv("SEQ_LEN", "72"))
MODE = sys.argv[1] if len(sys.argv) > 1 else "quick"
CITIES_QUICK = ["Warszawa", "Kraków"]
EPOCHS = 4 if MODE == "quick" else int(os.getenv("EPOCHS", "14"))
PATIENCE = int(os.getenv("PATIENCE", "3"))
ISSUE_HOUR = 23  # koniec doby (UTC+1 w CSV)


def daily_class_series(cities) -> dict[str, pd.Series]:
    """Doba -> klasa średniej dobowej PM2.5 (min. 18h pomiaru)."""
    out = {}
    for city, g in cities.items():
        g = g.set_index("time").sort_index()
        g["date"] = g.index.normalize()
        daily = g.groupby("date").agg(pm=("pm2_5", "mean"), n=("pm2_5", "count"))
        daily.loc[daily["n"] < 18, "pm"] = np.nan
        out[city] = daily["pm"].dropna().map(lambda v: classify(np.array([v]))[0])
    return out


def build_nowcast_index(cities, h, cutoff, gap):
    """Indeks jak exp_rnn.build_index (klasa w godzinie t+h)."""
    from exp_rnn import build_index
    return build_index(cities, h, cutoff, gap, use_pm=True)


def mats_and_extras(cities, city_names, use_pm=True):
    mats, extras = {}, {}
    for ci, city in enumerate(city_names):
        g = cities[city]
        ch = WEATHER_CH + (PM_CH if use_pm else []) + TIME_CH
        onehot = np.zeros((len(g), len(city_names)), dtype=np.float32)
        onehot[:, ci] = 1.0
        mat = np.concatenate([g[ch].to_numpy(dtype=np.float32), onehot], axis=1)
        mats[ci] = mat
        extras[ci] = g[EXTRA_FEATS].to_numpy(dtype=np.float32)
    return mats, extras


def build_daily_horizon_index(cities, city_names, horizon_days, cutoff, gap):
    """Okno godzinowe kończy się o ISSUE_HOUR doby I; etykieta = klasa doby I+horizon_days."""
    L = SEQ_LEN
    daily_cls = daily_class_series(cities)
    times = {ci: cities[city]["time"].to_numpy() for ci, city in enumerate(city_names)}
    train_idx, test_idx = [], []
    targets = {}
    persist = {}
    for ci, city in enumerate(city_names):
        g = cities[city].set_index("time").sort_index()
        cls = daily_cls[city]
        t_index = g.index
        issue_hours = t_index[(t_index.hour == ISSUE_HOUR)]
        targ = {}
        pers = {}
        for ts in issue_hours:
            day_i = ts.normalize()
            day_d = day_i + pd.Timedelta(days=horizon_days)
            if day_d not in cls.index:
                continue
            pos = t_index.get_indexer([ts], method="pad")[0]
            if pos < L - 1:
                continue
            y = int(cls.loc[day_d])
            prev = cls.loc[day_i - pd.Timedelta(days=1)] if (day_i - pd.Timedelta(days=1)) in cls.index else y
            targ[pos] = y
            pers[pos] = int(prev)
            tt = day_d  # podział chronologiczny po dniu CELU
            if tt < cutoff - gap:
                train_idx.append((ci, pos - L + 1, pos))
            elif tt >= cutoff:
                test_idx.append((ci, pos - L + 1, pos))
        targets[ci] = targ
        persist[ci] = pers
    return train_idx, test_idx, targets, persist


class DailySeqData(Dataset):
    def __init__(self, mats, extras, index, targets):
        self.mats, self.extras, self.index, self.targets = mats, extras, index, targets

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ci, start, end = self.index[i]
        seq = self.mats[ci][start : start + SEQ_LEN]
        return (
            torch.from_numpy(seq),
            torch.from_numpy(self.extras[ci][end]),
            int(self.targets[ci][end]),
        )


def scale_from_train(mats, extras, train_idx, L):
    train_rows = np.concatenate(
        [mats[ci][s : s + L] for ci, s, _ in train_idx[:: max(1, len(train_idx) // 15000)]]
    )
    mean = train_rows.mean(axis=0, keepdims=True)
    std = train_rows.std(axis=0, keepdims=True) + 1e-6
    for ci in mats:
        mats[ci] = ((mats[ci] - mean) / std).astype(np.float32)
    ex_rows = np.concatenate([extras[ci][e] for ci, _, e in train_idx[:: max(1, len(train_idx) // 15000)]])
    ex_mean = ex_rows.mean(axis=0, keepdims=True)
    ex_std = ex_rows.std(axis=0, keepdims=True) + 1e-6
    for ci in extras:
        extras[ci] = ((extras[ci] - ex_mean) / ex_std).astype(np.float32)


def train_eval_rnn(name, kind, mats, extras, train_idx, test_idx, targets, persist, class_weights):
    t0 = time.perf_counter()
    print(f"[{name}] okna: train={len(train_idx)} test={len(test_idx)}", flush=True)
    scale_from_train(mats, extras, train_idx, SEQ_LEN)
    tr_sorted = sorted(train_idx, key=lambda x: x[2])
    n_val = max(500, int(0.1 * len(tr_sorted)))
    val_idx, fit_idx = tr_sorted[-n_val:], tr_sorted[:-n_val]

    def loader(index, shuffle, ds_cls):
        ds = ds_cls(mats, extras, index, targets)
        return DataLoader(ds, batch_size=256, shuffle=shuffle, num_workers=0, drop_last=shuffle)

    fit_loader = loader(fit_idx, True, DailySeqData)
    val_loader = loader(val_idx, False, DailySeqData)
    test_loader = loader(test_idx, False, DailySeqData)

    device = "cpu"
    n_ch = mats[0].shape[1]
    model = RNN(kind, n_ch, len(EXTRA_FEATS), hidden=48).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))

    best_f1, best_state, patience = -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for seq, extra, y in fit_loader:
            opt.zero_grad()
            loss_fn(model(seq, extra), y).backward()
            opt.step()
        yv, pv = evaluate_daily(model, val_loader, device)
        f1 = f1_score(yv, pv, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_state, patience = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    if best_state:
        model.load_state_dict(best_state)

    yt, pt = evaluate_daily(model, test_loader, device)
    persist_y = np.array([persist[ci][e] for ci, _, e in test_idx])
    res = {
        "name": name,
        "acc": float(accuracy_score(yt, pt)),
        "bal": float(balanced_accuracy_score(yt, pt)),
        "f1": float(f1_score(yt, pt, average="macro", zero_division=0)),
        "persist_acc": float(accuracy_score(yt, persist_y)),
        "confusion": confusion_matrix(yt, pt, labels=[0, 1, 2]).tolist(),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    print(
        f"== {name}: acc={res['acc']:.4f} bal={res['bal']:.4f} f1={res['f1']:.4f} "
        f"| persystencja={res['persist_acc']:.4f}", flush=True)
    return res


def evaluate_daily(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for seq, extra, y in loader:
            logits = model(seq.to(device), extra.to(device))
            preds.append(logits.argmax(1).cpu().numpy())
            trues.append(y.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def run_nowcast(name, kind, cities, h, cutoff, gap, weights):
    from exp_rnn import build_index, run
    return run(name, kind, cities, h, True, cutoff, gap, weights)


def main():
    t0 = time.perf_counter()
    os.environ.setdefault("CSV_PATH", "/app/data/extended_training.csv")
    if MODE == "quick":
        os.environ["CITIES"] = ",".join(CITIES_QUICK)  # not used by load - patch below
    cities = load_city_frames(os.getenv("CSV_PATH", "/app/data/extended_training.csv"))
    if MODE == "quick":
        cities = {k: v for k, v in cities.items() if k in CITIES_QUICK}
    t_max = max(g["time"].max() for g in cities.values())
    cutoff = t_max - pd.Timedelta(days=TEST_DAYS)
    gap = pd.Timedelta(days=GAP_DAYS)
    city_names = sorted(cities)
    print(f"miasta={city_names} cutoff={cutoff.date()} SEQ_LEN={SEQ_LEN}", flush=True)

    all_y = []
    for g in cities.values():
        yy = classify(g["pm2_5"].to_numpy())
        all_y.append(yy[(g["time"] < cutoff - gap).to_numpy()])
    y_all = np.concatenate(all_y)
    counts = np.bincount(y_all, minlength=3)
    weights = (len(y_all) / (3 * counts)).tolist()

    results = []
    if MODE == "quick":
        results.append(run_nowcast("LSTM nowcast h=1", "lstm", cities, 1, cutoff, gap, weights))
        mats, extras = mats_and_extras(cities, city_names)
        tr, te, targ, pers = build_daily_horizon_index(cities, city_names, 1, cutoff, gap)
        results.append(
            train_eval_rnn("LSTM daily class h=1d", "lstm", mats, extras, tr, te, targ, pers, weights)
        )
    else:
        for h in (1, 3, 24):
            kinds = [("lstm", "LSTM"), ("gru", "GRU")] if h == 1 else [("lstm", "LSTM")]
            for kind, label in kinds:
                results.append(run_nowcast(f"{label} nowcast h={h}h", kind, cities, h, cutoff, gap, weights))
        mats, extras = mats_and_extras(cities, city_names)
        for horizon in (1, 2, 3, 4, 5):
            tr, te, targ, pers = build_daily_horizon_index(cities, city_names, horizon, cutoff, gap)
            results.append(
                train_eval_rnn(
                    f"LSTM daily-mean class h={horizon}d",
                    "lstm", mats, extras, tr, te, targ, pers, weights,
                )
            )
        tr, te, targ, pers = build_daily_horizon_index(cities, city_names, 1, cutoff, gap)
        results.append(
            train_eval_rnn("GRU daily-mean class h=1d", "gru", mats, extras, tr, te, targ, pers, weights)
        )

    out = "/tmp/exp_rnn_hourly_results.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"zapisano {out} ({time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    main()