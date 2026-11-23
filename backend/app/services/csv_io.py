"""Wczytywanie plików CSV z danymi pogodowymi."""

from __future__ import annotations

import io

import pandas as pd

MAX_BYTES = 30 * 1024 * 1024
MAX_CLASSIFY_ROWS = 5000

ALIASES = {
    "time": ["time", "datetime", "date", "data", "czas", "data_czas"],
    "temperature": ["temperature", "temperature_2m", "temp", "temperatura"],
    "humidity": ["humidity", "relative_humidity_2m", "wilgotnosc", "wilgotność"],
    "wind_speed": ["wind_speed", "wind_speed_10m", "wind", "wiatr", "predkosc_wiatru"],
    "pressure": ["pressure", "surface_pressure", "cisnienie", "ciśnienie"],
    "wind_direction": ["wind_direction", "wind_direction_10m", "kierunek_wiatru"],
    "precipitation": ["precipitation", "opady"],
    "cloud_cover": ["cloud_cover", "zachmurzenie"],
    "boundary_layer_height": ["boundary_layer_height", "blh", "warstwa_mieszania"],
    "shortwave_radiation": ["shortwave_radiation", "radiation", "promieniowanie"],
    "no2": ["no2", "nitrogen_dioxide", "dwutlenek_azotu"],
    "pm10": ["pm10", "pm_10"],
    "pm2_5": ["pm2_5", "pm25", "pm2.5", "pm_2_5"],
    "latitude": ["latitude", "lat", "szerokosc", "szerokość"],
    "longitude": ["longitude", "lon", "lng", "dlugosc", "długość"],
    "city": ["city", "miasto", "stacja", "station"],
}
REQUIRED = ["temperature", "humidity", "wind_speed", "pressure"]
NUMERIC = [k for k in ALIASES if k not in ("time", "city")]


def read_csv(content: bytes) -> pd.DataFrame:
    """Parse CSV bytes (comma or semicolon separated, decimal point or comma)."""
    if len(content) > MAX_BYTES:
        raise ValueError("Plik jest za duży (maksymalnie 30 MB).")
    for encoding in ("utf-8-sig", "cp1250"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Nie udało się odczytać kodowania pliku. Zapisz go jako UTF-8.")
    try:
        frame = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)
    except Exception as exc:  # noqa: BLE001 - pandas rzuca różne wyjątki
        raise ValueError("To nie wygląda na poprawny plik CSV.") from exc
    if frame.empty:
        raise ValueError("Plik CSV jest pusty.")
    return frame


def normalize(frame: pd.DataFrame, need_target: bool = False) -> pd.DataFrame:
    """Rename columns to canonical names and convert values to numbers."""
    lookup = {}
    for canonical, names in ALIASES.items():
        for name in names:
            lookup[name.lower()] = canonical
    renamed = {}
    for column in frame.columns:
        canonical = lookup.get(str(column).strip().lower())
        if canonical and canonical not in renamed.values():
            renamed[column] = canonical
    data = frame.rename(columns=renamed)[list(renamed.values())].copy()

    missing = [name for name in REQUIRED + (["pm2_5"] if need_target else []) if name not in data]
    if missing:
        raise ValueError(
            "Brakuje kolumn: " + ", ".join(missing) + ". Wymagane: temperature, humidity, "
            "wind_speed, pressure" + (", pm2_5, time" if need_target else "") + "."
        )
    for name in NUMERIC:
        if name in data:
            data[name] = pd.to_numeric(data[name].str.replace(",", ".", regex=False), errors="coerce")
    if "city" in data:
        data["city"] = data["city"].fillna("").astype(str).str.strip()
    if "time" in data:
        data["time"] = pd.to_datetime(data["time"], errors="coerce")
    elif need_target:
        raise ValueError("Do treningu potrzebna jest kolumna time (godzinowa data i czas).")
    return data


def training_frame(content: bytes) -> pd.DataFrame:
    """CSV -> frame in the format used by model training (hourly rows with pm2_5).

    Opcjonalna kolumna `city` pozwala uczyć jeden model na kilku miastach naraz:
    każde miasto musi mieć własną, godzinową serię.
    """
    data = normalize(read_csv(content), need_target=True).dropna(subset=["time"])
    if "city" in data and data["city"].replace("", pd.NA).notna().any():
        data["city"] = data["city"].replace("", "brak")
        key = ["city", "time"]
    else:
        data = data.drop(columns=["city"], errors="ignore")
        key = ["time"]
    data = data.sort_values(key).drop_duplicates(key)
    if len(data) < 500:
        raise ValueError("W pliku jest za mało wierszy (potrzeba co najmniej 500 godzin).")
    groups = data.groupby("city") if "city" in data else [(None, data)]
    for name, part in groups:
        step = part["time"].diff().dropna().median()
        if len(part) > 1 and step != pd.Timedelta(hours=1):
            where = f" dla miasta {name}" if name else ""
            raise ValueError(f"Dane muszą być godzinowe{where}: jeden wiersz na godzinę.")
    for name in ["wind_direction", "precipitation", "cloud_cover", "boundary_layer_height",
                 "shortwave_radiation", "no2", "pm10"]:
        if name not in data:
            data[name] = float("nan")
    return data.reset_index(drop=True)
