"""Sieci rekurencyjne (SimpleRNN, LSTM, GRU - jednokierunkowe i dwukierunkowe) w PyTorch.

Klasyfikator zgodny z interfejsem scikit-learn (BaseEstimator, ClassifierMixin), używany
w zakładce Modele -> Trening, Analiza oraz Pliki CSV.

Protokół bez wycieku przyszłości:
- okno sekwencji obejmuje wyłącznie przeszłe godziny [t - seq_len + 1, ..., t],
- w wariancie dwukierunkowym (bidirectional=True) sieć analizuje to przeszłe okno w przód
  (t-L+1 -> t) i wstecz (t -> t-L+1), łącząc stany końcowe obu kierunków,
- skaler (StandardScaler) i wczesne zatrzymanie są liczone wyłącznie na zbiorze treningowym,
- przy danych wielomiastowych okna budowane są osobno dla każdej lokalizacji (lat, lon).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# Ogranicz liczbę wątków CPU (stabilna wydajność w 1-2 vCPU kontenerach Azure)
try:
    torch.set_num_threads(min(2, max(1, torch.get_num_threads())))
except Exception:
    pass


class _RecurrentNet(nn.Module):
    """Warstwa rekurencyjna (RNN / LSTM / GRU, jedno- lub dwukierunkowa) + głowa klasyfikacyjna."""

    def __init__(
        self,
        kind: str,
        n_features: int,
        hidden_size: int,
        num_layers: int,
        bidirectional: bool,
        dropout: float,
        n_classes: int,
    ):
        super().__init__()
        rnn_map = {
            "rnn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU,
        }
        if kind not in rnn_map:
            raise ValueError(f"Nieznany typ komórki rekurencyjnej: {kind}")
        rnn_cls = rnn_map[kind]
        self.bidirectional = bidirectional
        self.rnn = rnn_cls(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, max(16, hidden_size)),
            nn.ReLU(),
            nn.Linear(max(16, hidden_size), n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        if self.bidirectional:
            # Łączymy końcowy stan przebiegu w przód (krok -1) i przebiegu wstecz (krok 0)
            half = out.shape[-1] // 2
            fwd_last = out[:, -1, :half]
            bwd_first = out[:, 0, half:]
            feat = torch.cat([fwd_last, bwd_first], dim=1)
        else:
            feat = out[:, -1, :]
        return self.head(feat)


def _is_chronological_hourly(X: Any) -> bool:
    """Wykrywa, czy wiersze stanowią ciągły szereg godzinowy (a nie losową próbkę SHAP/permutacji)."""
    if not isinstance(X, pd.DataFrame) or len(X) < 32:
        return False
    if "hour_sin" not in X.columns or "hour_cos" not in X.columns:
        return False
    hs = X["hour_sin"].to_numpy(dtype=np.float64)
    hc = X["hour_cos"].to_numpy(dtype=np.float64)
    angles = np.arctan2(hs, hc)
    # Sprawdź przyrost kąta godzinowego (1 godz. = 2*pi/24 rad lub 0 rad przy wielu miastach)
    sample_n = min(len(angles) - 1, 256)
    diff = (angles[1 : sample_n + 1] - angles[:sample_n]) % (2.0 * math.pi)
    step_1h = 2.0 * math.pi / 24.0
    near_step = (np.abs(diff - step_1h) < 0.08) | (diff < 0.05) | (np.abs(diff - 2.0 * math.pi) < 0.05)
    return float(near_step.mean()) >= 0.65


def _group_keys(X: Any) -> np.ndarray | None:
    """Zwraca klucze lokalizacji (lat, lon) dla danych wielomiastowych, albo None."""
    if not isinstance(X, pd.DataFrame):
        return None
    if "latitude" not in X.columns or "longitude" not in X.columns:
        return None
    lat = np.round(X["latitude"].to_numpy(dtype=np.float64), 2)
    lon = np.round(X["longitude"].to_numpy(dtype=np.float64), 2)
    keys = lat * 1000.0 + lon
    if len(np.unique(keys)) <= 1:
        return None
    return keys


def _build_windows(X_scaled: np.ndarray, seq_len: int, groups: np.ndarray | None) -> np.ndarray:
    """Buduje okna [N, seq_len, F] z przeszłych kroków (osobno per lokalizacja, bez wycieku)."""
    n, f = X_scaled.shape
    if seq_len <= 1:
        return X_scaled[:, None, :]

    out = np.empty((n, seq_len, f), dtype=np.float32)

    def _fill_slice(indices: np.ndarray) -> None:
        arr = X_scaled[indices]
        m = len(arr)
        pad = np.repeat(arr[:1], seq_len - 1, axis=0)
        padded = np.concatenate([pad, arr], axis=0)
        # Widok bez dodatkowego mnożenia w pamięci (sliding_window_view zwraca [m, seq_len, f])
        win = np.lib.stride_tricks.sliding_window_view(padded, seq_len, axis=0)
        # sliding_window_view ma kształt (m, f, seq_len) -> transponujemy do (m, seq_len, f)
        out[indices] = np.swapaxes(win, 1, 2)

    if groups is None:
        _fill_slice(np.arange(n))
    else:
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            if len(idx):
                _fill_slice(idx)
    return out


class RecurrentClassifier(BaseEstimator, ClassifierMixin):
    """Klasyfikator sekwencyjny PyTorch (SimpleRNN / LSTM / GRU, jedno- lub dwukierunkowy)."""

    def __init__(
        self,
        kind: str = "lstm",
        bidirectional: bool = False,
        hidden_size: int = 32,
        num_layers: int = 1,
        seq_len: int = 12,
        epochs: int = 8,
        batch_size: int = 512,
        learning_rate: float = 0.002,
        dropout: float = 0.15,
        random_state: int = 42,
    ):
        self.kind = kind
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.seq_len = seq_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.random_state = random_state

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_cached_net", None)
        return state

    def _new_net(self) -> _RecurrentNet:
        return _RecurrentNet(
            kind=self.kind,
            n_features=self.n_features_,
            hidden_size=int(self.hidden_size),
            num_layers=int(self.num_layers),
            bidirectional=bool(self.bidirectional),
            dropout=float(self.dropout),
            n_classes=len(self.classes_),
        )

    def _get_net(self) -> _RecurrentNet:
        net = getattr(self, "_cached_net", None)
        if net is None:
            net = self._new_net()
            state_dict = {k: torch.from_numpy(v.copy()) for k, v in self.weights_.items()}
            net.load_state_dict(state_dict)
            net.eval()
            self._cached_net = net
        return net

    def fit(self, X, y):
        torch.manual_seed(int(self.random_state))
        np.random.seed(int(self.random_state))

        X_arr = np.asarray(X, dtype=np.float32)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        y_arr = np.asarray(y)

        self.encoder_ = LabelEncoder().fit(y_arr)
        self.classes_ = self.encoder_.classes_
        y_enc = self.encoder_.transform(y_arr).astype(np.int64)
        self.n_features_ = int(X_arr.shape[1])

        self.scaler_ = StandardScaler().fit(X_arr)
        X_scaled = np.clip(self.scaler_.transform(X_arr), -8.0, 8.0).astype(np.float32)

        use_seq = len(X_arr) >= int(self.seq_len) and (
            _is_chronological_hourly(X) or isinstance(X, pd.DataFrame)
        )
        seq_len = int(self.seq_len) if use_seq else 1
        groups = _group_keys(X) if use_seq else None
        windows = _build_windows(X_scaled, seq_len, groups)

        # Wagi klas (balanced)
        n_classes = len(self.classes_)
        counts = np.bincount(y_enc, minlength=n_classes).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        weights = (len(y_enc) / (n_classes * counts)).astype(np.float32)
        weights = np.clip(weights, 0.5, 6.0)

        # Chronologiczny podział fit/val (ostatnie 12% na early stopping)
        n_total = len(y_enc)
        n_val = max(64, int(0.12 * n_total)) if n_total >= 400 else 0
        if n_val > 0 and n_total - n_val >= 128:
            X_fit, y_fit = windows[:-n_val], y_enc[:-n_val]
            X_val, y_val = windows[-n_val:], y_enc[-n_val:]
        else:
            X_fit, y_fit = windows, y_enc
            X_val, y_val = None, None

        net = self._new_net()
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=float(self.learning_rate), weight_decay=1e-4
        )
        criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))

        fit_ds = TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit))
        fit_loader = DataLoader(
            fit_ds,
            batch_size=min(int(self.batch_size), max(32, len(X_fit))),
            shuffle=True,
            drop_last=False,
        )

        best_val_loss = float("inf")
        best_state: dict[str, np.ndarray] | None = None
        stale_epochs = 0
        max_stale = 3

        for _ in range(int(self.epochs)):
            net.train()
            for bx, by in fit_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = net(bx)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()

            if X_val is not None:
                net.eval()
                val_losses = []
                with torch.no_grad():
                    for start in range(0, len(X_val), 1024):
                        vx = torch.from_numpy(X_val[start : start + 1024])
                        vy = torch.from_numpy(y_val[start : start + 1024])
                        val_losses.append(float(criterion(net(vx), vy).item()) * len(vy))
                vloss = sum(val_losses) / len(X_val)
                if vloss < best_val_loss - 1e-4:
                    best_val_loss = vloss
                    best_state = {
                        k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()
                    }
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= max_stale:
                        break

        if best_state is None:
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}

        self.weights_ = best_state
        self._cached_net = None
        return self

    def predict_proba(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        X_scaled = np.clip(self.scaler_.transform(X_arr), -8.0, 8.0).astype(np.float32)

        if _is_chronological_hourly(X) and len(X_arr) >= int(self.seq_len):
            windows = _build_windows(X_scaled, int(self.seq_len), _group_keys(X))
        else:
            # Pojedynczy przypadek (Analiza) albo losowe perturbacje (SHAP / permutation importance)
            windows = X_scaled[:, None, :]

        net = self._get_net()
        probs_list = []
        with torch.no_grad():
            for start in range(0, len(windows), 1024):
                bx = torch.from_numpy(windows[start : start + 1024])
                logits = net(bx)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                probs_list.append(probs)
        return np.concatenate(probs_list, axis=0)

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
