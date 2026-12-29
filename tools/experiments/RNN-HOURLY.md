# Sieci rekurencyjne (LSTM / GRU) — eksperymenty godzinowe

## Porównanie reprezentacji wejścia

| Skrypt | Wejście | Horyzont | Uwagi |
|---|---|---|---|
| `train_production_bundle.py` | Cechy dobowe + plasterki sub-dobowe (ERA5 + GIOŚ + adaptacyjny CAMS) | Klasa średniej dobowej na dni **1–5** | Dwugałęziowy zespół drzewiasty (Adaptive-CAMS + Pogoda/GIOŚ). |
| `exp_rnn.py` | **Sekwencja 72 h** × kanały godzinowe (ERA5 + GIOŚ + czas) + pogoda w godzinie celu | Klasa **chwilowa** PM2.5 za **h** godzin | Sieć rekurencyjna widzi pełną sekwencję godzinową (bez zwijania do doby). |
| `exp_rnn_hourly.py` | Jak wyżej + tryb **`daily`** i **`nowcast`** `h ∈ {1, 3, 24}` | Średnia dobowa **1–5 dni** lub nowcast godzinowy | Ten sam protokół chronologiczny (train ≤ 2023-09-30, val Q4-2023, test = 2024, luka 7 dni). |

**Wniosek:** ~90–93% accuracy dotyczy **prognozy krótkoterminowej godzinowej (h = 1 h)**, gdzie silna jest autokorelacja pomiaru (persystencja ~91,5%). Prognoza dobowa na 1–5 dni ma naturalnie niższy sufit (~82% średnio, ~86% na dzień +1).

## Uruchomienie (kontener `airq2-backend`)

```bash
docker cp tools/experiments/exp_rnn.py airq2-backend:/tmp/
docker cp tools/experiments/exp_rnn_hourly.py airq2-backend:/tmp/

# Szybki test (2 miasta):
docker exec airq2-backend python /tmp/exp_rnn_hourly.py quick

# Pełne 6 miast:
docker exec airq2-backend python /tmp/exp_rnn_hourly.py full
```

Zmienne środowiskowe: `CSV_PATH` (domyślnie `/app/data/extended_training.csv`), `EPOCHS`, `PATIENCE`, `SEQ_LEN` (domyślnie 72).
