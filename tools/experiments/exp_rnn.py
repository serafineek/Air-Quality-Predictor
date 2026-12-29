"""Eksperyment 2: LSTM/GRU na oknach czasowych (72h) z uczciwym podziałem chronologicznym.

Sekwencja: ostatnie L godzin przed chwilą prognozy t0 = T - h (pogoda + PM2.5/NO2/PM10 + czas
+ one-hot miasta). Do głowy dochodzi wektor pogody w godzinie celu T (jak 'idealna prognoza',
ta sama informacja, którą dostaje LightGBM). Skalery liczone TYLKO na oknach treningowych.
Okna treningowe: cel < cutoff - 7 dni; testowe: cel >= cutoff (okno może sięgać przed cutoff -
to legalna informacja dostępna w chwili prognozy).

Wymaga torch (w kontenerze: pip install torch --index-url https://download.pytorch.org/whl/cpu).
Uruchomienie:
  docker cp tools/experiments/exp_rnn.py airq2-backend:/tmp/
  docker exec airq2-backend python /tmp/exp_rnn.py quick   # szybki test (2 miasta)
  docker exec airq2-backend python /tmp/exp_rnn.py full    # pełny zestaw (6 miast)
Zmienne: CSV_PATH (domyślnie /app/data/base_training.csv), EPOCHS, PATIENCE, ONLY (filtr nazw).

Tryby:
  quick: 2 miasta, LSTM h=1, 3 epoki - walidacja i pomiar czasu
  full:  6 miast, LSTM+GRU h=1, LSTM h=24, LSTM pogoda-only h=1
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset

RANDOM_STATE = 42
TEST_DAYS = 365
GAP_DAYS = 7
L = 72  # długość okna

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

import os

MODE = sys.argv[1] if len(sys.argv) > 1 else "quick"
CITIES = ["Warszawa", "Kraków"] if MODE == "quick" else None
EPOCHS = 3 if MODE == "quick" else int(os.getenv("EPOCHS", "12"))
PATIENCE = int(os.getenv("PATIENCE", "2"))
ONLY = os.getenv("ONLY", "")  # opcjonalny filtr nazw scenariuszy

WEATHER_CH = [
    "temperature", "humidity", "wind_speed", "pressure", "wind_dir_sin", "wind_dir_cos",
    "precipitation", "cloud_cover", "boundary_layer_height", "shortwave_radiation",
]
PM_CH = ["pm2_5_in", "no2", "pm10"]
TIME_CH = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
EXTRA_FEATS = WEATHER_CH + TIME_CH + [
    "wind_mean_24h", "temp_mean_24h", "pressure_change_24h", "blh_mean_24h", "heating_season",
]


def classify(v):
    return np.where(v <= 15, 0, np.where(v <= 35, 1, 2)).astype(int)


def load_city_frames(path):
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    cities = {}
    for city, g in df.groupby("city"):
        if CITIES and city not in CITIES:
            continue
        g = g.sort_values("time").drop_duplicates("time").set_index("time")
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        g = g.reindex(full)
        g.index.name = "time"
        # braki (w tym cale wypadajace godziny serii): interpolacja czasowa, potem mediana
        for col in ("temperature", "humidity", "wind_speed", "pressure",
                    "boundary_layer_height", "no2", "pm10", "shortwave_radiation",
                    "wind_direction", "precipitation", "cloud_cover"):
            g[col] = g[col].interpolate(method="time", limit_direction="both")
            g[col] = g[col].fillna(g[col].median()).fillna(0.0)
        wd = np.deg2rad(g["wind_direction"].to_numpy(dtype=float))
        g["wind_dir_sin"], g["wind_dir_cos"] = np.sin(wd), np.cos(wd)
        hour = g.index.hour.to_numpy(dtype=float)
        doy = g.index.dayofyear.to_numpy(dtype=float)
        g["hour_sin"], g["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
        g["doy_sin"], g["doy_cos"] = np.sin(2 * np.pi * doy / 366), np.cos(2 * np.pi * doy / 366)
        g["heating_season"] = pd.Series(g.index.month, index=g.index).isin([10, 11, 12, 1, 2, 3]).astype(float)
        g["pm2_5_in"] = g["pm2_5"].interpolate(method="time", limit_direction="both")
        g["pm2_5_in"] = g["pm2_5_in"].fillna(g["pm2_5"].median())
        g["wind_mean_24h"] = g["wind_speed"].rolling(24, min_periods=1).mean()
        g["temp_mean_24h"] = g["temperature"].rolling(24, min_periods=1).mean()
        g["pressure_change_24h"] = (g["pressure"] - g["pressure"].shift(24)).fillna(0.0)
        g["blh_mean_24h"] = g["boundary_layer_height"].rolling(24, min_periods=1).mean()
        cities[city] = g.reset_index()
    return cities


class SeqData(Dataset):
    def __init__(self, mats, extras, index):
        self.mats, self.extras, self.index = mats, extras, index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ci, start, tidx = self.index[i]
        seq = self.mats[ci][start:start + L]
        return torch.from_numpy(seq), torch.from_numpy(self.extras[ci][tidx]), int(self.y[i]) if hasattr(self, "y") else 0


def build_index(cities, h, cutoff, gap, use_pm=True):
    """Zwraca macierze kanałów, ekstry, indeksy train/test i etykiety/persystencję."""
    mats, extras, targets, times_all, persist = {}, {}, {}, {}, {}
    city_names = sorted(cities)
    for ci, city in enumerate(city_names):
        g = cities[city]
        ch = WEATHER_CH + (PM_CH if use_pm else []) + TIME_CH
        onehot = np.zeros((len(g), len(city_names)), dtype=np.float32)
        onehot[:, ci] = 1.0
        mat = np.concatenate(
            [g[ch].to_numpy(dtype=np.float32), onehot], axis=1
        )
        mats[ci] = mat
        extras[ci] = g[EXTRA_FEATS].to_numpy(dtype=np.float32)
        targets[ci] = classify(g["pm2_5"].to_numpy())
        targets[ci][g["pm2_5"].isna().to_numpy()] = -1  # brak pomiaru = bez etykiety
        times_all[ci] = g["time"].to_numpy()
        persist[ci] = classify(g["pm2_5"].shift(h).to_numpy(dtype=float))

    train_idx, test_idx = [], []
    for ci, city in enumerate(city_names):
        t = times_all[ci]
        for start in range(0, len(t) - L - h + 1):
            tidx = start + L - 1 + h  # indeks godziny celu
            if targets[ci][tidx] < 0 or persist[ci][tidx] < 0:
                continue
            tt = t[tidx]
            if tt < cutoff - gap:
                train_idx.append((ci, start, tidx))
            elif tt >= cutoff:
                test_idx.append((ci, start, tidx))
    return mats, extras, targets, persist, train_idx, test_idx, city_names


class RNN(nn.Module):
    def __init__(self, kind, n_ch, n_extra, hidden=64, n_classes=3):
        super().__init__()
        self.bidirectional = kind.startswith("bi")
        base_kind = kind[2:] if self.bidirectional else kind
        rnn_map = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
        rnn_cls = rnn_map[base_kind]
        self.rnn = rnn_cls(n_ch, hidden, batch_first=True, bidirectional=self.bidirectional)
        out_dim = hidden * (2 if self.bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(out_dim + n_extra, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, n_classes)
        )

    def forward(self, seq, extra):
        out, _ = self.rnn(seq)
        if self.bidirectional:
            half = out.shape[-1] // 2
            last = torch.cat([out[:, -1, :half], out[:, 0, half:]], dim=1)
        else:
            last = out[:, -1]
        return self.head(torch.cat([last, extra], dim=1))


def evaluate(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for seq, extra, y in loader:
            logits = model(seq.to(device), extra.to(device))
            preds.append(logits.argmax(1).cpu().numpy())
            trues.append(y.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def run(name, kind, cities, h, use_pm, cutoff, gap, class_weights):
    t0 = time.perf_counter()
    mats, extras, targets, persist, tr_idx, te_idx, city_names = build_index(
        cities, h, cutoff, gap, use_pm
    )
    print(f"[{name}] okna: train={len(tr_idx)} test={len(te_idx)} (budowa {time.perf_counter()-t0:.0f}s)")

    # skalery TYLKO z danych treningowych (wiersze okien treningowych)
    train_rows = np.concatenate(
        [mats[ci][s:s + L] for ci, s, _ in tr_idx[:: max(1, len(tr_idx) // 20000)]]
    )
    mean = train_rows.mean(axis=0, keepdims=True)
    std = train_rows.std(axis=0, keepdims=True) + 1e-6
    n_ch = mats[0].shape[1]
    for ci in mats:
        mats[ci] = ((mats[ci] - mean) / std).astype(np.float32)
    # skaler ekstry rowniez TYLKO z wierszy treningowych (godziny celu okien train)
    ex_rows = np.concatenate([extras[ci][t] for ci, _, t in tr_idx[:: max(1, len(tr_idx) // 20000)]])
    ex_mean = ex_rows.mean(axis=0, keepdims=True)
    ex_std = ex_rows.std(axis=0, keepdims=True) + 1e-6
    for ci in extras:
        extras[ci] = ((extras[ci] - ex_mean) / ex_std).astype(np.float32)
    assert not any(np.isnan(mats[ci]).any() for ci in mats), "NaN w macierzach kanalow"
    assert not any(np.isnan(extras[ci]).any() for ci in extras), "NaN w ekstrach"

    # podział train -> train/val (ostatnie 10% chronologicznie)
    tr_sorted = sorted(tr_idx, key=lambda x: x[2])
    n_val = max(1, int(0.1 * len(tr_sorted)))
    val_idx, fit_idx = tr_sorted[-n_val:], tr_sorted[:-n_val]

    def make_loader(index, shuffle):
        ds = SeqData(mats, extras, index)
        ys = np.array([targets[ci][t] for ci, _, t in index])
        ds.y = ys
        return DataLoader(ds, batch_size=256, shuffle=shuffle, num_workers=0, drop_last=shuffle)

    fit_loader = make_loader(fit_idx, True)
    val_loader = make_loader(val_idx, False)
    test_loader = make_loader(te_idx, False)

    device = "cpu"
    model = RNN(kind, n_ch, len(EXTRA_FEATS)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    weights = torch.tensor(class_weights, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    best_f1, best_state, patience = -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        te0 = time.perf_counter()
        for seq, extra, y in fit_loader:
            opt.zero_grad()
            loss = loss_fn(model(seq, extra), y)
            loss.backward()
            opt.step()
        yv, pv = evaluate(model, val_loader, device)
        f1 = f1_score(yv, pv, average="macro", zero_division=0)
        acc = accuracy_score(yv, pv)
        print(f"  epoka {epoch}: val f1={f1:.4f} acc={acc:.4f} ({time.perf_counter()-te0:.0f}s)")
        if f1 > best_f1:
            best_f1, best_state, patience = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= PATIENCE:
                print("  early stop")
                break
    if best_state:
        model.load_state_dict(best_state)

    yt, pt = evaluate(model, test_loader, device)
    persist_test = np.array([persist[ci][t] for ci, _, t in te_idx])
    majority = int(np.bincount(np.array([targets[ci][t] for ci, _, t in tr_idx if targets[ci][t] >= 0]), minlength=3).argmax())
    res = {
        "name": name,
        "acc": float(accuracy_score(yt, pt)),
        "bal": float(balanced_accuracy_score(yt, pt)),
        "f1": float(f1_score(yt, pt, average="macro", zero_division=0)),
        "confusion": confusion_matrix(yt, pt, labels=[0, 1, 2]).tolist(),
        "persist_acc": float(accuracy_score(yt, persist_test)),
        "persist_bal": float(balanced_accuracy_score(yt, persist_test)),
        "majority_acc": float((yt == majority).mean()),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    print(
        f"== {name}: acc={res['acc']:.4f} bal={res['bal']:.4f} f1={res['f1']:.4f} "
        f"| persystencja acc={res['persist_acc']:.4f} bal={res['persist_bal']:.4f} "
        f"| majority={res['majority_acc']:.4f} | {res['seconds']:.0f}s"
    )
    print("  confusion:", res["confusion"])
    return res


def main():
    t0 = time.perf_counter()
    cities = load_city_frames(os.getenv("CSV_PATH", "/app/data/base_training.csv"))
    t_max = max(g["time"].max() for g in cities.values())
    cutoff = t_max - pd.Timedelta(days=TEST_DAYS)
    gap = pd.Timedelta(days=GAP_DAYS)
    print(f"miasta: {sorted(cities)}, cutoff={cutoff.date()}, przygotowanie {time.perf_counter()-t0:.0f}s")

    # wagi klas z treningu (balanced jak w aplikacji)
    all_y = []
    for g in cities.values():
        yy = classify(g["pm2_5"].to_numpy())
        all_y.append(yy[(g["time"] < cutoff - gap).to_numpy()])
    y_all = np.concatenate(all_y)
    counts = np.bincount(y_all, minlength=3)
    weights = (len(y_all) / (3 * counts)).tolist()
    print("wagi klas:", [round(w, 3) for w in weights], "| rozkład:", counts.tolist())

    results = []
    if MODE == "quick":
        results.append(run("LSTM h=1 (quick)", "lstm", cities, h=1, use_pm=True, cutoff=cutoff, gap=gap, class_weights=weights))
    else:
        scenarios = [
            ("SimpleRNN h=1", "rnn", 1, True, weights),
            ("Bi-RNN h=1", "birnn", 1, True, weights),
            ("LSTM h=1", "lstm", 1, True, weights),
            ("Bi-LSTM h=1", "bilstm", 1, True, weights),
            ("GRU h=1", "gru", 1, True, weights),
            ("Bi-GRU h=1", "bigru", 1, True, weights),
            ("LSTM h=1 bez wag", "lstm", 1, True, [1.0, 1.0, 1.0]),
            ("LSTM h=24", "lstm", 24, True, weights),
            ("LSTM h=1 pogoda-only", "lstm", 1, False, weights),
        ]
        for name, kind, h, use_pm, w in scenarios:
            if ONLY and ONLY not in name:
                continue
            results.append(run(name, kind, cities, h=h, use_pm=use_pm, cutoff=cutoff, gap=gap, class_weights=w))
    with open("/tmp/exp_rnn_results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("zapisano /tmp/exp_rnn_results.json")


if __name__ == "__main__":
    main()
