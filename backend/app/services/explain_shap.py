"""Wyjaśnianie modeli biblioteką SHAP (wartości Shapleya).

Każda cecha dostaje wartość SHAP: o ile przesuwa prawdopodobieństwo danej klasy względem
średniego przypadku z danych uczących. Używamy algorytmu permutacyjnego, który działa dla
każdego modelu (w tym dla sieci neuronowej i boostingu histogramowego).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import shap

from app.services.air_quality import CLASS_LABELS
from app.services.features import FEATURE_LABELS

SUMMARY_ROWS = 80
BACKGROUND_ROWS = 40
SHAP_CLASS = len(CLASS_LABELS) - 1  # wyjaśniamy klasę „Niebezpieczny”
TOP_FEATURES = 12


def _proba(model, frame: pd.DataFrame) -> np.ndarray:
    raw = model.predict_proba(frame)
    full = np.zeros((raw.shape[0], len(CLASS_LABELS)))
    for column, cls in enumerate(model.classes_):
        full[:, int(cls)] = raw[:, column]
    return full


def make_background(X_train: pd.DataFrame, size: int = BACKGROUND_ROWS) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    pick = rng.choice(len(X_train), size=min(size, len(X_train)), replace=False)
    return X_train.iloc[pick].reset_index(drop=True)


def _explain(model, background: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Array (rows, features, classes) of SHAP values."""
    columns = list(background.columns)

    def predict(values: np.ndarray) -> np.ndarray:
        return _proba(model, pd.DataFrame(values, columns=columns))

    masker = shap.maskers.Independent(background.to_numpy(dtype=float), max_samples=len(background))
    explainer = shap.Explainer(predict, masker, algorithm="permutation")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = explainer(rows[columns].to_numpy(dtype=float), max_evals=2 * len(columns) + 1 + 20)
    values = np.asarray(result.values)
    if values.ndim == 2:  # model z jedną klasą wyjściową
        values = values[:, :, None]
    return values


def shap_summary(model, X_test: pd.DataFrame, background: pd.DataFrame, rows: int = SUMMARY_ROWS) -> dict[str, Any]:
    """Data for a SHAP summary plot (beeswarm) of the 'hazardous' class."""
    rng = np.random.default_rng(11)
    pick = rng.choice(len(X_test), size=min(rows, len(X_test)), replace=False)
    sample = X_test.iloc[pick].reset_index(drop=True)
    values = _explain(model, background, sample)[:, :, min(SHAP_CLASS, 2)]

    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)[::-1][:TOP_FEATURES]
    names = [sample.columns[i] for i in order]
    ranks = sample[names].rank(pct=True).to_numpy()  # 0..1, kolor punktu = wartość cechy
    return {
        "class": CLASS_LABELS[SHAP_CLASS],
        "n_rows": int(len(sample)),
        "features": names,
        "labels": [FEATURE_LABELS.get(n, n) for n in names],
        "mean_abs": [round(float(importance[i]), 5) for i in order],
        "values": [[round(float(values[r, i]), 4) for i in order] for r in range(len(sample))],
        "ranks": [[round(float(x), 3) for x in row] for row in ranks],
    }


def shap_for_row(bundle: dict[str, Any], row: pd.DataFrame, class_index: int) -> dict[str, Any] | None:
    """SHAP values of a single row for one class (data for a force/waterfall plot)."""
    background = bundle.get("background")
    if background is None:
        return None
    model = bundle["model"]
    features = list(background.columns)
    values = _explain(model, background, row[features])[0, :, class_index]
    base = float(_proba(model, background)[:, class_index].mean())
    order = np.argsort(np.abs(values))[::-1]
    top = order[:8]
    rest = float(values[order[8:]].sum()) if len(order) > 8 else 0.0
    items = [
        {
            "feature": features[i],
            "label": FEATURE_LABELS.get(features[i], features[i]),
            "value": round(float(row[features[i]].iloc[0]), 2),
            "shap": round(float(values[i]), 4),
        }
        for i in top
    ]
    return {
        "class": CLASS_LABELS[class_index],
        "base": round(base, 4),
        "output": round(base + float(values.sum()), 4),
        "items": items,
        "rest": round(rest, 4),
    }
