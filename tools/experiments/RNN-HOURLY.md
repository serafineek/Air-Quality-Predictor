# Sieci rekurencyjne (LSTM / GRU) — ścieżka obrony pracy

## Audyt: czy sieć widzi godziny?

| Ścieżka | Wejście | Horyzont | Uwagi |
|---------|---------|----------|--------|
| `train_daily*.py` + LightGBM V3 | **Wiersze dobowe** — średnie dobowe PM2.5/CAMS/ERA5 + wybrane plasterki (noc/wieczór) | Klasa średniej dobowej na dni **1–5** | To nie jest „spłaszczony LSTM” — to **inny model** (drzewa), bez sekwencji godzinowej. |
| Planowany `train_daily_rnn.py` na macierzy V3 | Wektor cech dobowych | 1–5 dni | **Nie uruchamiać jako dowód RNN** — nauczyciel słusznie odrzuca to jako porównanie rekurencyjne. |
| **`exp_rnn.py`** | **Sekwencja 72 h** × kanały godzinowe (ERA5 + GIOŚ + czas) + pogoda w godzinie celu | Klasa **chwilowa** PM2.5 za **h** godzin | Godziny **nie** są zwijane do doby przed wejściem do LSTM/GRU. |
| **`exp_rnn_hourly.py`** (ten pakiet) | Jak wyżej + tryb **`daily`** | Klasa **średniej dobowej** na dzień **I+h** (prognoza z końca doby I) oraz **`nowcast`** h∈{1,3,24} | Ten sam protokół co LightGBM: train ≤2023-09-30, walidacja Q4-2023 (early stop), test=2024, luka 7 dni. |

**Wniosek:** ~90–92% accuracy w projekcie dotyczy **nowcastu godzinowego (h≈1 h)**, gdzie persystencja daje ~91,5%. To **nie jest sufit** dla prognozy dobowej na 5 dni (~80% — zob. raport `internal/`).

## Uruchomienie (kontener `airq2-backend`)

```bash
docker cp tools/experiments/exp_rnn.py airq2-backend:/tmp/
docker cp tools/experiments/exp_rnn_hourly.py airq2-backend:/tmp/
docker exec airq2-backend python -c "import torch; print(torch.__version__)"

# Porównanie obronne — najpierw szybki dym (2 miasta):
docker exec airq2-backend python /tmp/exp_rnn_hourly.py quick

# Pełne 6 miast (CPU, ~1–3 h zależnie od EPOCHS):
docker exec airq2-backend python /tmp/exp_rnn_hourly.py full
```

Wyniki JSON: `/tmp/exp_rnn_hourly_results.json` (kopiuj do `tools/experiments/results/` jeśli wersjonujecie obronę).

Zmienne: `CSV_PATH` (domyślnie `/app/data/extended_training.csv`), `EPOCHS`, `PATIENCE`, `SEQ_LEN` (domyślnie 72).

## Co raportować obok LightGBM V3 (0,8028 na teście 2024, zadanie 1–5 dni)

1. **Nowcast h=1** — LSTM, GRU: acc / bal / F1 + **persystencja** (jak w `exp_rnn.py`).
2. **Średnia dobowa h=1…5** z sekwencji godzinowej — acc / bal / F1 + persystencja klasy z poprzedniej doby.
3. Jawne zdanie: **90% to horyzont godzinowy, ~80% to horyzont 5 dni dobowych** — różne zadania.