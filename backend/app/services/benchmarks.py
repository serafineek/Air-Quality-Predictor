"""Zestawienie metryk z uczciwych eksperymentów (offline) — te same liczby co w raportach."""

from __future__ import annotations

# Źródła: internal/daily-forecast-80-percent-final.md,
# internal/sequence-models-90-percent-experiment.md (sklep agenta, 2026-12-08).

BENCHMARKS = {
    "updated": "2026-12-08",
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
            "title": "Prognoza dobowa 1–5 dni (produkcja v8)",
            "subtitle": "LightGBM specjaliści per horyzont, test 2024",
            "columns": ["model", "accuracy", "balanced_accuracy", "f1"],
            "rows": [
                {
                    "model": "Persystencja (klasa z doby I)",
                    "accuracy": 0.6446,
                    "balanced_accuracy": None,
                    "f1": None,
                },
                {
                    "model": "LightGBM dobowy V3_NO2 (dni 1–5, średnia)",
                    "accuracy": 0.8024,
                    "balanced_accuracy": 0.77,
                    "f1": 0.7591,
                    "production": True,
                    "note": "test 2024, train_daily_final_fast 2026-12-08",
                },
            ],
        },
        {
            "id": "daily_per_h",
            "title": "Prognoza dobowa V3_NO2 — trafność per horyzont",
            "subtitle": "Ten sam zamrożony test 2024, osobny specjalista LightGBM na każdy dzień +1…+5",
            "columns": ["model", "accuracy", "balanced_accuracy", "f1"],
            "rows": [
                {"model": "Dzień +1 (h=1)", "accuracy": 0.833, "balanced_accuracy": None, "f1": None},
                {"model": "Dzień +2 (h=2)", "accuracy": 0.808, "balanced_accuracy": None, "f1": None},
                {"model": "Dzień +3 (h=3)", "accuracy": 0.796, "balanced_accuracy": None, "f1": None},
                {"model": "Dzień +4 (h=4)", "accuracy": 0.784, "balanced_accuracy": None, "f1": None},
                {"model": "Dzień +5 (h=5)", "accuracy": 0.791, "balanced_accuracy": None, "f1": None},
            ],
        },
    ],
    "training_pool": {
        "file": "extended_training.csv",
        "cities": ["Wrocław", "Gdańsk", "Kraków", "Rzeszów", "Warszawa", "Katowice"],
        "description": "Te same wiersze co w bazie treningowej na wolumenie backend-data (GIOŚ + ERA5).",
    },
    "daily_mission": {
        "target_accuracy": 0.85,
        "best_offline_accuracy": 0.8024,
        "best_offline_label": "V3_NO2 (walidacja Q4-2023, test 2024 jeden pomiar)",
        "production_accuracy": 0.8024,
        "production_label": "V3_NO2 (pakiet daily_ensemble)",
        "gap_pp": 4.8,
        "reached_target": False,
        "note": "Luka liczona względem najlepszego uczciwego offline (~80,3%), nie 85%.",
    },
}


def benchmark_payload() -> dict:
    return BENCHMARKS