"""Zestawienie metryk z eksperymentów offline (chronologiczny test 2024)."""

from __future__ import annotations

BENCHMARKS = {
    "updated": "2026-12-28",
    "protocol_hourly": "Test: ostatni rok 2024, 6 miast, pomiary GIOŚ, split chronologiczny.",
    "protocol_daily": "Test: rok 2024, horyzonty 1–5 dni, klasa dobowej średniej PM2.5 (GIOŚ).",
    "sections": [
        {
            "id": "hourly",
            "title": "Horyzont godzinowy (nowcast)",
            "subtitle": "h≈1 h: klasa z pomiaru zna się z godziny T−1",
            "columns": ["model", "accuracy", "balanced_accuracy", "f1"],
            "rows": [
                {
                    "model": "Persystencja (klasa sprzed 1 h)",
                    "accuracy": 0.9148,
                    "balanced_accuracy": 0.8935,
                    "f1": 0.8946,
                },
                {
                    "model": "Średnia krocząca PM (wczoraj o tej porze)",
                    "accuracy": 0.7417,
                    "balanced_accuracy": 0.6296,
                    "f1": None,
                },
                {
                    "model": "LightGBM (sekwencje + cechy kroczące)",
                    "accuracy": 0.9187,
                    "balanced_accuracy": 0.9047,
                    "f1": 0.896,
                },
                {
                    "model": "LSTM (okno 72 h)",
                    "accuracy": 0.917,
                    "balanced_accuracy": 0.9144,
                    "f1": 0.8947,
                },
                {
                    "model": "GRU (okno 72 h)",
                    "accuracy": 0.899,
                    "balanced_accuracy": 0.9107,
                    "f1": 0.8802,
                },
            ],
        },
        {
            "id": "hourly_24",
            "title": "Horyzont ~24 h (jutro, ta sama pora)",
            "subtitle": "h=24: znany jest pomiar sprzed doby",
            "columns": ["model", "accuracy", "balanced_accuracy", "f1"],
            "rows": [
                {
                    "model": "Persystencja",
                    "accuracy": 0.667,
                    "balanced_accuracy": 0.5636,
                    "f1": 0.5647,
                },
                {
                    "model": "LightGBM",
                    "accuracy": 0.6953,
                    "balanced_accuracy": 0.648,
                    "f1": 0.6263,
                },
                {
                    "model": "LSTM",
                    "accuracy": 0.601,
                    "balanced_accuracy": 0.615,
                    "f1": 0.55,
                    "note": "zakres 0,589–0,612 w powtórzeniach",
                },
            ],
        },
        {
            "id": "daily",
            "title": "Prognoza dobowa (1–5 dni)",
            "subtitle": "Czysty test 2024 (6 miast GIOŚ, bez brakujących etykiet, luka 7 dni)",
            "columns": ["model", "accuracy", "balanced_accuracy", "f1"],
            "rows": [
                {
                    "model": "Persystencja (klasa z ostatniej doby)",
                    "accuracy": 0.6446,
                    "balanced_accuracy": None,
                    "f1": None,
                },
                {
                    "model": "Poprzedni LightGBM (1400 drzew, balanced)",
                    "accuracy": 0.7992,
                    "balanced_accuracy": 0.7423,
                    "f1": 0.7258,
                    "note": "log-loss 1,24 (przetrenowany)",
                },
                {
                    "model": "Zespół dwugałęziowy: Adaptive-CAMS + Pogoda/GIOŚ (1–5 dni)",
                    "accuracy": 0.8188,
                    "balanced_accuracy": 0.7246,
                    "f1": 0.736,
                    "production": True,
                    "note": "log-loss 0,43; binarna (>15 µg/m³): 86,0%",
                },
            ],
        },
        {
            "id": "daily_per_h",
            "title": "Prognoza dobowa — trafność na kolejne dni",
            "subtitle": "Test 2024, osobny zespół dwugałęziowy dla horyzontu +1…+5 dni",
            "columns": ["model", "accuracy", "balanced_accuracy", "f1"],
            "rows": [
                {"model": "Dzień +1 (h=1)", "accuracy": 0.8621, "balanced_accuracy": None, "f1": None},
                {"model": "Dzień +2 (h=2)", "accuracy": 0.8205, "balanced_accuracy": None, "f1": None},
                {"model": "Dzień +3 (h=3)", "accuracy": 0.8024, "balanced_accuracy": None, "f1": None},
                {"model": "Dzień +4 (h=4)", "accuracy": 0.8029, "balanced_accuracy": None, "f1": None},
                {"model": "Dzień +5 (h=5)", "accuracy": 0.8061, "balanced_accuracy": None, "f1": None},
            ],
        },
    ],
    "training_pool": {
        "file": "extended_training.csv",
        "cities": ["Wrocław", "Gdańsk", "Kraków", "Rzeszów", "Warszawa", "Katowice"],
        "description": "Pomiary GIOŚ + pogoda ERA5 w bazie treningowej backendu.",
    },
}


def benchmark_payload() -> dict:
    return BENCHMARKS