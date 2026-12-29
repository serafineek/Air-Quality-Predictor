"""Zestawienie metryk z eksperymentów offline (chronologiczny test 2024, luka 7 dni)."""

from __future__ import annotations

BENCHMARKS = {
    "updated": "2026-12-29",
    "protocol_hourly": "Test: rok 2024, 6 miast GIOŚ, podział chronologiczny (train <= 2023-12-24, luka 7 dni), pogoda archiwalna ERA5.",
    "protocol_daily": "Test: rok 2024, horyzonty 1–5 dni, klasa dobowej średniej PM2.5 (GIOŚ), archiwum ERA5/CAMS (górny pułap bez błędu wielodniowej prognozy pogody NWP).",
    "sections": [
        {
            "id": "hourly",
            "title": "Prognoza krótkoterminowa (+1 h, +3 h, +6 h)",
            "subtitle": "Czysty test 2024, 6 miast GIOŚ + ERA5, zespół LightGBM + regresja przyrostów log1p + XGBoost + HistGB",
            "columns": ["model", "accuracy", "balanced_accuracy", "f1"],
            "rows": [
                {
                    "model": "Persystencja (+1 h - klasa sprzed godziny)",
                    "accuracy": 0.9158,
                    "balanced_accuracy": 0.8943,
                    "f1": 0.8943,
                },
                {
                    "model": "LSTM (+1 h, okno 72 h)",
                    "accuracy": 0.917,
                    "balanced_accuracy": 0.9144,
                    "f1": 0.8947,
                },
                {
                    "model": "GRU (+1 h, okno 72 h)",
                    "accuracy": 0.899,
                    "balanced_accuracy": 0.9107,
                    "f1": 0.8802,
                },
                {
                    "model": "Zespół godzinowy (+1 h)",
                    "accuracy": 0.9259,
                    "balanced_accuracy": 0.9082,
                    "f1": 0.9078,
                    "production": True,
                    "note": "log-loss 0,19; binarna (>15 µg/m³): 94,2%",
                },
                {
                    "model": "Zespół godzinowy (+3 h · persystencja 82,0%)",
                    "accuracy": 0.8522,
                    "balanced_accuracy": 0.8147,
                    "f1": 0.8137,
                    "production": True,
                    "note": "log-loss 0,35; binarna (>15 µg/m³): 88,6%",
                },
                {
                    "model": "Zespół godzinowy (+6 h · persystencja 73,6%)",
                    "accuracy": 0.8096,
                    "balanced_accuracy": 0.7551,
                    "f1": 0.7551,
                    "production": True,
                    "note": "log-loss 0,45; binarna (>15 µg/m³): 85,4%",
                },
            ],
        },
        {
            "id": "daily",
            "title": "Prognoza dobowa (1–5 dni)",
            "subtitle": "Test offline 2024 (6 miast GIOŚ, archiwum ERA5/CAMS, luka 7 dni - w prognozie na żywo błąd rośnie z błędem pogody NWP)",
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
            "title": "Prognoza dobowa - trafność na kolejne dni",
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
        {
            "id": "binary_15",
            "title": "Przekroczenie progu 15 µg/m³ (wytyczna dobowa WHO)",
            "subtitle": "Klasyfikacja binarna (≤15 vs >15 µg/m³) na teście 2024; dla modeli +1/+3/+6 h próg stosowany jest do odczytów godzinowych",
            "columns": ["model", "accuracy", "balanced_accuracy", "f1"],
            "rows": [
                {"model": "Krótkoterminowa +1 h", "accuracy": 0.9422, "balanced_accuracy": None, "f1": None, "production": True},
                {"model": "Krótkoterminowa +3 h", "accuracy": 0.886, "balanced_accuracy": None, "f1": None, "production": True},
                {"model": "Krótkoterminowa +6 h", "accuracy": 0.854, "balanced_accuracy": None, "f1": None, "production": True},
                {"model": "Dobowa 1–5 dni (średnia)", "accuracy": 0.8604, "balanced_accuracy": None, "f1": None, "production": True},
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
