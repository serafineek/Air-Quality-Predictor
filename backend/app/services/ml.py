"""Trening, ocena i wyjaśnianie modeli klasyfikujących jakość powietrza.

Modele uczą się na kilku latach danych godzinowych. Ocena jest chronologiczna: model
uczy się na starszych danych, a sprawdzany jest na najnowszym roku, którego nie widział.
To uczciwsze niż losowy podział, bo w praktyce przewidujemy przyszłość na podstawie przeszłości.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from app.config import settings
from app.services.air_quality import CLASS_LABELS, classify_pm25
from app.services.explain_shap import make_background, shap_summary
from app.services.features import (
    BASE_FEATURES,
    FEATURE_GROUPS,
    FEATURES,
    build_features,
    history_tables,
    fill_missing,
    row_from_values,
)
from app.services.rnn_models import RecurrentClassifier

RANDOM_STATE = 42
MIN_ROWS = 500
CV_SPLITS = 4
CV_GAP_HOURS = 24 * 7  # przerwa między treningiem a walidacją, żeby sąsiednie godziny nie przeciekały
TEST_DAYS = 365
PERMUTATION_ROWS = 2500
PERMUTATION_REPEATS = 3

ALGORITHM_LABELS = {
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "hist_gradient_boosting": "Gradient Boosting (histogramowy)",
    "stacking": "Zespół modeli (stacking)",
    "mlp": "Sieć neuronowa (MLP)",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "decision_tree": "Drzewo decyzyjne",
    "rnn": "Sieć rekurencyjna (SimpleRNN)",
    "birnn": "Sieć rekurencyjna dwukierunkowa (Bi-RNN)",
    "lstm": "Sieć LSTM (jednokierunkowa)",
    "bilstm": "Sieć Bi-LSTM (dwukierunkowa)",
    "gru": "Sieć GRU (jednokierunkowa)",
    "bigru": "Sieć Bi-GRU (dwukierunkowa)",
}

RECURRENT_MODELS = ("rnn", "birnn", "lstm", "bilstm", "gru", "bigru")

# name -> (kind, min, max, default)
# Wartości domyślne (ostatni element) są dostrojone losowym przeszukiwaniem na pomiarach GIOŚ
# z 6 miast (walidacja na ostatnim roku zbioru uczącego, bez użycia zbioru testowego).
PARAM_SPECS: dict[str, dict[str, tuple[str, float, float, Any]]] = {
    "xgboost": {
        "n_estimators": ("int", 50, 800, 500),
        "learning_rate": ("float", 0.01, 0.5, 0.0284),
        "max_depth": ("int", 2, 12, 10),
        "subsample": ("float", 0.5, 1.0, 0.7108),
    },
    "lightgbm": {
        "n_estimators": ("int", 50, 800, 614),
        "learning_rate": ("float", 0.01, 0.5, 0.0414),
        "num_leaves": ("int", 8, 128, 39),
        "colsample_bytree": ("float", 0.4, 1.0, 0.8766),
    },
    "hist_gradient_boosting": {
        "max_iter": ("int", 20, 600, 304),
        "learning_rate": ("float", 0.01, 0.5, 0.0496),
        "max_depth": ("int", 2, 20, 10),
        "l2_regularization": ("float", 0.0, 10.0, 6.3429),
    },
    "stacking": {
        "rf_trees": ("int", 30, 300, 100),
        "hgb_iter": ("int", 30, 400, 150),
    },
    "mlp": {
        "hidden_units": ("int", 8, 256, 64),
        "hidden_layers": ("int", 1, 3, 2),
        "alpha": ("float", 0.000001, 0.1, 0.001),
        "max_iter": ("int", 50, 500, 200),
    },
    "random_forest": {
        "n_estimators": ("int", 10, 500, 205),
        "max_depth": ("int", 1, 40, 22),
        "min_samples_leaf": ("int", 1, 50, 12),
    },
    "gradient_boosting": {
        "n_estimators": ("int", 10, 300, 150),
        "learning_rate": ("float", 0.01, 1.0, 0.1),
        "max_depth": ("int", 1, 10, 3),
    },
    "decision_tree": {
        "max_depth": ("int", 1, 30, 8),
        "min_samples_leaf": ("int", 1, 50, 15),
    },
    "rnn": {
        "hidden_size": ("int", 16, 128, 32),
        "seq_len": ("int", 4, 48, 12),
        "epochs": ("int", 3, 25, 8),
    },
    "birnn": {
        "hidden_size": ("int", 16, 128, 32),
        "seq_len": ("int", 4, 48, 12),
        "epochs": ("int", 3, 25, 8),
    },
    "lstm": {
        "hidden_size": ("int", 16, 128, 32),
        "seq_len": ("int", 4, 48, 12),
        "epochs": ("int", 3, 25, 8),
    },
    "bilstm": {
        "hidden_size": ("int", 16, 128, 32),
        "seq_len": ("int", 4, 48, 12),
        "epochs": ("int", 3, 25, 8),
    },
    "gru": {
        "hidden_size": ("int", 16, 128, 32),
        "seq_len": ("int", 4, 48, 12),
        "epochs": ("int", 3, 25, 8),
    },
    "bigru": {
        "hidden_size": ("int", 16, 128, 32),
        "seq_len": ("int", 4, 48, 12),
        "epochs": ("int", 3, 25, 8),
    },
}


# Stały zestaw uczony za każdym razem (parametry dostrojone na danych GIOŚ, patrz PARAM_SPECS).
DEFAULT_MODELS = [
    "xgboost",
    "lightgbm",
    "hist_gradient_boosting",
    "random_forest",
    "mlp",
    "decision_tree",
    "rnn",
    "birnn",
    "lstm",
    "bilstm",
    "gru",
    "bigru",
]


def clean_params(algorithm: str, raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate user-supplied hyperparameters against the whitelist."""
    if algorithm not in PARAM_SPECS:
        raise ValueError(f"Nieznany algorytm: {algorithm}")

    raw = raw or {}
    cleaned: dict[str, Any] = {}
    for name, (kind, low, high, default) in PARAM_SPECS[algorithm].items():
        value = raw.get(name)
        if value is None or value == "":
            cleaned[name] = default
            continue
        try:
            number = float(value) if kind == "float" else int(value)
        except (TypeError, ValueError):
            raise ValueError(f"Parametr {name} musi być liczbą.") from None
        if not low <= number <= high:
            raise ValueError(f"Parametr {name} musi mieścić się w zakresie {low}–{high}.")
        cleaned[name] = number
    return cleaned


class EncodedXGB(BaseEstimator, ClassifierMixin):
    """XGBoost wymaga klas 0..K-1 bez dziur; ta nakładka koduje etykiety (np. {0, 2} -> {0, 1})."""

    def __init__(self, n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample

    def fit(self, X, y, sample_weight=None):
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        self.model_ = XGBClassifier(
            n_estimators=int(self.n_estimators),
            learning_rate=self.learning_rate,
            max_depth=int(self.max_depth),
            subsample=self.subsample,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        self.model_.fit(X, self.encoder_.transform(y), sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _hist_gb(**overrides):
    options = dict(
        class_weight="balanced",
        early_stopping=False,
        random_state=RANDOM_STATE,
    )
    options.update(overrides)
    return HistGradientBoostingClassifier(**options)


def _mlp_pipeline(hidden: tuple[int, ...], alpha: float, max_iter: int):
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=hidden,
            alpha=alpha,
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
            random_state=RANDOM_STATE,
        ),
    )


def build_estimator(algorithm: str, params: dict[str, Any]):
    if algorithm == "random_forest":
        return RandomForestClassifier(
            **params, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
        )
    if algorithm == "hist_gradient_boosting":
        return _hist_gb(**params)
    if algorithm == "xgboost":
        return EncodedXGB(**params)
    if algorithm == "lightgbm":
        return LGBMClassifier(
            **params,
            subsample=0.8,
            subsample_freq=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    if algorithm == "mlp":
        hidden = (int(params["hidden_units"]),) * int(params["hidden_layers"])
        return _mlp_pipeline(hidden, params["alpha"], params["max_iter"])
    if algorithm == "stacking":
        return StackingClassifier(
            estimators=[
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=params["rf_trees"],
                        max_depth=12,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
                ("hgb", _hist_gb(max_iter=params["hgb_iter"], learning_rate=0.08, max_depth=6)),
                ("mlp", _mlp_pipeline((48, 24), 0.001, 150)),
            ],
            final_estimator=LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            stack_method="predict_proba",
            cv=3,
            n_jobs=1,
        )
    if algorithm == "decision_tree":
        return DecisionTreeClassifier(
            **params, class_weight="balanced", random_state=RANDOM_STATE
        )
    if algorithm == "gradient_boosting":
        return GradientBoostingClassifier(**params, random_state=RANDOM_STATE)
    if algorithm in ("rnn", "birnn", "lstm", "bilstm", "gru", "bigru"):
        bidirectional = algorithm.startswith("bi")
        kind = algorithm[2:] if bidirectional else algorithm
        return RecurrentClassifier(
            kind=kind,
            bidirectional=bidirectional,
            hidden_size=int(params["hidden_size"]),
            seq_len=int(params["seq_len"]),
            epochs=int(params["epochs"]),
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Nieznany algorytm: {algorithm}")


def _oversample(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Częściowo wyrównuje klasy (sieć neuronowa nie przyjmuje wag klas)."""
    rng = np.random.default_rng(RANDOM_STATE)
    counts = np.bincount(y, minlength=len(CLASS_LABELS))
    target = int(0.7 * counts.max())
    indices = [np.arange(len(y))]
    for cls, count in enumerate(counts):
        if 0 < count < target:
            members = np.flatnonzero(y == cls)
            indices.append(rng.choice(members, size=target - count, replace=True))
    chosen = np.concatenate(indices)
    return X.iloc[chosen], y[chosen]


def _fit(estimator, algorithm: str, X: pd.DataFrame, y: np.ndarray):
    if algorithm in ("gradient_boosting", "xgboost"):
        estimator.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    elif algorithm == "mlp":
        X_res, y_res = _oversample(X, y)
        estimator.fit(X_res, y_res)
    else:
        estimator.fit(X, y)
    return estimator


def _full_proba(model, X: pd.DataFrame) -> np.ndarray:
    """Probabilities with one column per class, even if the model saw fewer."""
    raw = model.predict_proba(X)
    full = np.zeros((raw.shape[0], len(CLASS_LABELS)))
    for column, cls in enumerate(model.classes_):
        full[:, int(cls)] = raw[:, column]
    return full


def class_probabilities(model, X: pd.DataFrame) -> np.ndarray:
    """Per-row probabilities for every class (columns follow CLASS_LABELS)."""
    return _full_proba(model, X)


def _macro_auc(y_true: np.ndarray, proba: np.ndarray) -> float | None:
    """One-vs-rest AUC averaged over the classes present in y_true."""
    scores = []
    for cls in range(len(CLASS_LABELS)):
        positives = y_true == cls
        if 0 < positives.sum() < len(y_true):
            scores.append(roc_auc_score(positives, proba[:, cls]))
    return float(np.mean(scores)) if scores else None


def _thin(values: np.ndarray, limit: int = 80) -> list[float]:
    if len(values) <= limit:
        return [round(float(v), 4) for v in values]
    picks = np.unique(np.linspace(0, len(values) - 1, limit).round().astype(int))
    return [round(float(values[i]), 4) for i in picks]


def _roc_curves(y_true: np.ndarray, proba: np.ndarray) -> dict[str, dict[str, Any]]:
    curves = {}
    for cls, label in enumerate(CLASS_LABELS):
        positives = y_true == cls
        if 0 < positives.sum() < len(y_true):
            fpr, tpr, _ = roc_curve(positives, proba[:, cls])
            # fpr i tpr przerzedzamy tymi samymi indeksami, żeby punkty się zgadzały
            if len(fpr) > 80:
                picks = np.unique(np.linspace(0, len(fpr) - 1, 80).round().astype(int))
                fpr, tpr = fpr[picks], tpr[picks]
            curves[label] = {
                "fpr": [round(float(v), 4) for v in fpr],
                "tpr": [round(float(v), 4) for v in tpr],
                "auc": round(float(roc_auc_score(positives, proba[:, cls])), 4),
            }
    return curves


def evaluate(
    model, X_test: pd.DataFrame, y_test: np.ndarray, times_test: pd.Series
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Scalar metrics plus the detailed material for charts (confusion matrix, ROC, ...)."""
    proba = _full_proba(model, X_test)
    predicted = model.predict(X_test)
    labels = list(range(len(CLASS_LABELS)))

    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
        "f1": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
        "auc": _macro_auc(y_test, proba),
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, predicted, labels=labels, zero_division=0
    )
    metrics["precision"] = float(np.mean(precision[support > 0])) if (support > 0).any() else 0.0
    metrics["recall"] = float(np.mean(recall[support > 0])) if (support > 0).any() else 0.0

    curves = _roc_curves(y_test, proba)
    per_class = []
    for cls, label in enumerate(CLASS_LABELS):
        per_class.append(
            {
                "label": label,
                "precision": float(precision[cls]),
                "recall": float(recall[cls]),
                "f1": float(f1[cls]),
                "support": int(support[cls]),
                "auc": curves.get(label, {}).get("auc"),
            }
        )

    months = pd.to_datetime(times_test).dt.strftime("%Y-%m").to_numpy()
    monthly = []
    for month in sorted(set(months)):
        mask = months == month
        if mask.sum() >= 24:
            monthly.append(
                {
                    "month": month,
                    "n": int(mask.sum()),
                    "accuracy": float(accuracy_score(y_test[mask], predicted[mask])),
                }
            )

    details = {
        "per_class": per_class,
        "confusion": confusion_matrix(y_test, predicted, labels=labels).tolist(),
        "roc": curves,
        "monthly": monthly,
    }
    return metrics, details


def group_importance(model, X_test: pd.DataFrame, y_test: np.ndarray) -> dict[str, float]:
    """Permutation importance of feature groups on held-out data (drop of macro F1).

    All columns of a group (e.g. temperature and its daily mean and change) are shuffled
    together, so related features do not hide each other's importance.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    if len(X_test) > PERMUTATION_ROWS:
        pick = rng.choice(len(X_test), size=PERMUTATION_ROWS, replace=False)
        X_s, y_s = X_test.iloc[pick].reset_index(drop=True), y_test[pick]
    else:
        X_s, y_s = X_test.reset_index(drop=True), y_test

    base = f1_score(y_s, model.predict(X_s), average="macro", zero_division=0)
    drops: dict[str, float] = {}
    for key, group in FEATURE_GROUPS.items():
        members = [name for name in group["members"] if name in X_s.columns]
        if not members:
            continue
        losses = []
        for _ in range(PERMUTATION_REPEATS):
            shuffled = X_s.copy()
            order = rng.permutation(len(X_s))
            shuffled[members] = X_s[members].to_numpy()[order]
            score = f1_score(y_s, model.predict(shuffled), average="macro", zero_division=0)
            losses.append(base - score)
        drops[key] = max(0.0, float(np.mean(losses)))
    return drops


HISTORY_COLUMNS = [
    "pm_lag",
    "pm_mean_24",
    "pm_mean_48",
    "no2_lag",
    "no2_mean_24",
    "pm10_lag",
    "pm10_mean_24",
]
HISTORY_AGE_PROBABILITIES = [0.2, 0.4, 0.4]  # bez historii / znamy wczoraj / znamy przedwczoraj


def _prepare_series(frame: pd.DataFrame):
    """Features and labels for one hourly series (one location)."""
    hourly = frame.sort_values("time").set_index("time")
    full_index = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    hourly = hourly[~hourly.index.duplicated()].reindex(full_index)
    hourly.index.name = "time"
    tables = history_tables(hourly[[c for c in ("pm2_5", "no2", "pm10") if c in hourly.columns]])
    hourly = hourly.reset_index()

    features = build_features(hourly)
    valid = (hourly["pm2_5"].notna() & features[BASE_FEATURES].notna().all(axis=1)).to_numpy()
    return (
        features[valid],
        hourly.loc[valid, "time"],
        hourly.loc[valid, "pm2_5"],
        {age: table.reset_index(drop=True)[valid] for age, table in tables.items()},
    )


def apply_history(X: pd.DataFrame, hist: dict, medians: dict, ages: np.ndarray) -> pd.DataFrame:
    """Wstawia do cech stężenia sprzed `ages` dób (0 = brak historii, wartości typowe)."""
    ages = np.asarray(ages).copy()
    out = X.copy()
    for age in (1, 2):
        missing = hist[age]["pm_mean_24"].isna().to_numpy()
        ages[(ages == age) & missing] = 0
    for column in HISTORY_COLUMNS:
        values = np.full(len(X), float(medians[column]))
        for age in (1, 2):
            mask = ages == age
            values[mask] = hist[age][column].to_numpy()[mask]
        # pojedyncza luka w pomiarach nie może zostać NaN (sieć neuronowa jej nie przyjmie)
        values = np.where(np.isnan(values), float(medians[column]), values)
        out[column] = values
    out["history_age"] = ages.astype(float)
    return out


def prepare_dataset(frame: pd.DataFrame):
    """Hourly features, class labels and timestamps for every complete hour.

    Jeśli ramka ma kolumnę `city`, cechy liczone są osobno dla każdego miasta
    (okna kroczące nie mogą mieszać stacji), a potem wszystko łączone i sortowane po czasie.
    Zwraca też stężenia z poprzednich dób (hist), z których składamy cechy historii.
    """
    if "city" in frame.columns:
        parts = [_prepare_series(part) for _, part in frame.groupby("city")]
        features = pd.concat([p[0] for p in parts])
        times_all = pd.concat([p[1] for p in parts])
        pm = pd.concat([p[2] for p in parts])
        hist = {age: pd.concat([p[3][age] for p in parts]) for age in (1, 2)}
        order = np.argsort(times_all.to_numpy(), kind="stable")
        features, times_all, pm = features.iloc[order], times_all.iloc[order], pm.iloc[order]
        hist = {age: table.iloc[order].reset_index(drop=True) for age, table in hist.items()}
    else:
        features, times_all, pm, hist = _prepare_series(frame)
        hist = {age: table.reset_index(drop=True) for age, table in hist.items()}
    if len(features) < MIN_ROWS:
        raise ValueError("Za mało danych do wytrenowania modeli.")

    features = features.copy()
    features["history_age"] = 0.0
    for column in HISTORY_COLUMNS:
        features[column] = hist[1][column].to_numpy()
    times = times_all.reset_index(drop=True)
    y = pm.map(classify_pm25).astype(int).to_numpy()

    if len(np.unique(y)) < 2:
        raise ValueError(
            "W pobranych danych występuje tylko jedna klasa jakości powietrza, "
            "nie da się nauczyć klasyfikatora. Wybierz inną lokalizację."
        )
    return features.reset_index(drop=True), y, times, hist


def _short_scores(model, X: pd.DataFrame, y: np.ndarray) -> dict[str, float | None]:
    proba = _full_proba(model, X)
    predicted = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "auc": _macro_auc(y, proba),
    }


def chronological_split(times: pd.Series) -> tuple[np.ndarray, np.ndarray, pd.Timestamp]:
    """Train on the past, test on the most recent period.

    With at least ~18 months of data the test set is the last 12 months (all four seasons);
    with less, the last quarter of the period. A week-long gap before the test period keeps
    neighbouring hours from leaking between the sets.
    """
    t_min, t_max = times.min(), times.max()
    if (t_max - t_min).days >= 540:
        cutoff = t_max - pd.Timedelta(days=TEST_DAYS)
    else:
        cutoff = t_min + (t_max - t_min) * 0.75
    gap = pd.Timedelta(days=7)
    train_idx = np.flatnonzero((times < cutoff - gap).to_numpy())
    test_idx = np.flatnonzero((times >= cutoff).to_numpy())
    return train_idx, test_idx, cutoff


Progress = Callable[[str, float], None]


def train_models(
    frame: pd.DataFrame,
    specs: list[tuple[str, dict | None]],
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Train and evaluate every requested model on the same chronological split."""
    notify = progress or (lambda message, fraction: None)
    notify("Przygotowuję cechy", 0.0)

    raw_features, y, times, hist = prepare_dataset(frame)
    train_idx, test_idx, cutoff = chronological_split(times)
    if len(train_idx) < MIN_ROWS or len(test_idx) < 100:
        raise ValueError("Za mało danych, żeby podzielić je na część uczącą i testową.")

    # Mediany wyłącznie ze zbioru treningowego (bez wycieku z roku testowego); history_age domyślnie 0.
    medians = {
        k: float(v)
        for k, v in raw_features.iloc[train_idx].median().fillna(0.0).to_dict().items()
    }
    medians["history_age"] = 0.0
    X = fill_missing(raw_features, medians).reset_index(drop=True)

    # Uczymy na mieszance: część godzin z historią (dziś/jutro), część bez (dalsze dni).
    ages = np.random.default_rng(RANDOM_STATE).choice([0, 1, 2], size=len(X), p=HISTORY_AGE_PROBABILITIES)
    X_mixed = apply_history(X, hist, medians, ages)
    X_train, y_train = X_mixed.iloc[train_idx], y[train_idx]
    X_no_hist = apply_history(X, hist, medians, np.zeros(len(X), dtype=int))
    X_train_no_hist = X_no_hist.iloc[train_idx]
    X_test_mixed = X_mixed.iloc[test_idx]
    # Główne metryki: bez historii (sama pogoda - spójnie między testem a CV).
    X_test = X_no_hist.iloc[test_idx]
    X_test_today = apply_history(X, hist, medians, np.full(len(X), 1)).iloc[test_idx]
    X_test_tomorrow = apply_history(X, hist, medians, np.full(len(X), 2)).iloc[test_idx]
    y_test = y[test_idx]
    times_train = times.iloc[train_idx].reset_index(drop=True)
    times_test = times.iloc[test_idx]
    if len(np.unique(y_train)) < 2:
        raise ValueError("Zbiór treningowy zawiera tylko jedną klasę. Wybierz inną lokalizację.")

    majority = int(np.bincount(y_train).argmax())
    dataset = {
        "n_samples": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X.shape[1]),
        "period_start": times.min().date().isoformat(),
        "period_end": times.max().date().isoformat(),
        "train_end": times.iloc[train_idx].max().date().isoformat(),
        "test_start": times_test.min().date().isoformat(),
        "years": round(float((times.max() - times.min()).days / 365.25), 1),
        "split": "chronologiczny",
        "baseline_accuracy": float((y_test == majority).mean()),
        "class_distribution": {
            CLASS_LABELS[i]: int((y == i).sum()) for i in range(len(CLASS_LABELS))
        },
        "class_distribution_test": {
            CLASS_LABELS[i]: int((y_test == i).sum()) for i in range(len(CLASS_LABELS))
        },
    }

    steps_per_model = CV_SPLITS + 4
    background = make_background(X_train)
    total_steps = steps_per_model * len(specs)
    done = 0

    def step(message: str) -> None:
        nonlocal done
        notify(message, done / total_steps)
        done += 1

    models = []
    for algorithm, raw_params in specs:
        params = clean_params(algorithm, raw_params)
        label = ALGORITHM_LABELS[algorithm]
        started = time.perf_counter()
        estimator = build_estimator(algorithm, params)

        # Czasowe okna CV liczone po dacie (prawdziwa 7-dniowa luka także dla wielu miast),
        # oceniane na X_train_no_hist (spójnie z X_test).
        cv_folds = []
        t0, t1 = times_train.min(), times_train.max()
        span = t1 - t0
        gap_td = pd.Timedelta(hours=CV_GAP_HOURS)
        for fold in range(1, CV_SPLITS + 1):
            step(f"{label}: walidacja krzyżowa {fold}/{CV_SPLITS}")
            val_start = t0 + span * (fold / (CV_SPLITS + 1))
            val_end = t0 + span * ((fold + 1) / (CV_SPLITS + 1))
            fit_idx = np.flatnonzero((times_train < val_start - gap_td).to_numpy())
            val_idx = np.flatnonzero(((times_train >= val_start) & (times_train <= val_end)).to_numpy())
            if len(fit_idx) < 100 or len(val_idx) < 50 or len(np.unique(y_train[fit_idx])) < 2:
                continue
            fold_est = clone(estimator)
            if algorithm in RECURRENT_MODELS:
                fold_est.epochs = max(4, int(params["epochs"]) // 2)
            fold_model = _fit(fold_est, algorithm, X_train.iloc[fit_idx], y_train[fit_idx])
            fold_pred = fold_model.predict(X_train_no_hist.iloc[val_idx])
            cv_folds.append(
                {
                    "fold": fold,
                    "train_size": int(len(fit_idx)),
                    "val_size": int(len(val_idx)),
                    "f1": float(f1_score(y_train[val_idx], fold_pred, average="macro", zero_division=0)),
                }
            )

        step(f"{label}: uczenie na całym zbiorze treningowym")
        model = _fit(estimator, algorithm, X_train, y_train)

        step(f"{label}: ocena na najnowszych danych")
        metrics, details = evaluate(model, X_test, y_test, times_test)
        scores = [fold["f1"] for fold in cv_folds]
        metrics["cv_f1_mean"] = float(np.mean(scores)) if scores else None
        metrics["cv_f1_std"] = float(np.std(scores)) if scores else None
        details["cv_folds"] = cv_folds
        details["short_term"] = {
            "today": _short_scores(model, X_test_today, y_test),
            "tomorrow": _short_scores(model, X_test_tomorrow, y_test),
        }

        step(f"{label}: ważność cech")
        drops = group_importance(model, X_test_mixed, y_test)
        total = sum(drops.values())
        importance = {key: (value / total if total > 0 else 0.0) for key, value in drops.items()}
        details["importance_drop"] = {key: round(value, 5) for key, value in drops.items()}

        step(f"{label}: wartości SHAP")
        try:
            details["shap"] = shap_summary(model, X_test, background)
        except Exception:  # noqa: BLE001 - SHAP nie może przerwać treningu
            details["shap"] = None

        models.append(
            {
                "algorithm": algorithm,
                "params": params,
                "metrics": metrics,
                "details": details,
                "feature_importance": importance,
                "seconds": round(time.perf_counter() - started, 2),
                "estimator": model,
            }
        )

    notify("Gotowe", 1.0)
    return {"dataset": dataset, "medians": medians, "background": background, "models": models}


def explain_prediction(
    bundle: dict[str, Any], values: dict[str, float | None], when: datetime | None = None
) -> dict[str, Any]:
    """Predict a class and estimate how much each group of inputs pushed the result.

    For each group (temperature, wind, humidity, pressure, ...) we replace its values with
    the training medians and measure how the probability of the predicted class changes.
    A positive effect means "this weather makes the predicted class more likely than typical
    weather would". This is a what-if explanation, not SHAP.
    """
    model = bundle["model"]
    features = bundle.get("features") or FEATURES
    medians = bundle["medians"]
    when = when or datetime.now(ZoneInfo(settings.NOTIFY_TIMEZONE))

    row = row_from_values(values, features, medians, when)
    probabilities = _full_proba(model, row)[0]
    predicted = int(np.argmax(probabilities))
    has_history = "history_age" in row.columns and float(row["history_age"].iloc[0]) > 0.0

    contributions = []
    for key, group in FEATURE_GROUPS.items():
        if key == "history" and not has_history:
            continue
        members = [name for name in group["members"] if name in features]
        if not members:
            continue
        baseline_row = row.copy()
        for name in members:
            baseline_row[name] = medians.get(name, 0.0)
        baseline_prob = _full_proba(model, baseline_row)[0][predicted]
        primary = group["primary"]
        contributions.append(
            {
                "feature": key,
                "label": group["label"],
                "unit": group["unit"],
                "value": float(row[primary].iloc[0]) if primary in row.columns else None,
                "baseline": float(medians.get(primary, 0.0)) if primary else None,
                "effect": float(probabilities[predicted] - baseline_prob),
            }
        )
    contributions.sort(key=lambda item: abs(item["effect"]), reverse=True)

    shap_values = None
    try:
        from app.services.explain_shap import shap_for_row

        shap_values = shap_for_row(bundle, row, predicted)
    except Exception:  # noqa: BLE001 - wyjaśnienie SHAP jest dodatkiem
        shap_values = None

    return {
        "predicted_index": predicted,
        "shap": shap_values,
        "probabilities": {
            CLASS_LABELS[i]: float(probabilities[i]) for i in range(len(CLASS_LABELS))
        },
        "contributions": contributions,
    }
