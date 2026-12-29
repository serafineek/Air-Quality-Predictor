"""Cechy modelu: pogoda z danej godziny, pora doby i roku oraz średnie z poprzednich godzin.

Smog zależy nie tylko od pogody "teraz", ale też od tego, jak długo trwa bezwietrzna,
mroźna pogoda (pył się kumuluje) i od pory dnia (szczyt grzewczy, ruch). Dlatego do czterech
podstawowych cech dokładamy cechy czasowe i okna z poprzednich godzin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE_FEATURES = ["temperature", "humidity", "wind_speed", "pressure"]
OPTIONAL_WEATHER = ["wind_direction", "precipitation", "cloud_cover"]

FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "pressure",
    "wind_dir_sin",
    "wind_dir_cos",
    "precipitation",
    "cloud_cover",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "heating_season",
    "wind_mean_6h",
    "wind_mean_24h",
    "temp_mean_24h",
    "temp_change_24h",
    "humidity_mean_24h",
    "pressure_change_3h",
    "pressure_change_24h",
    "precip_sum_24h",
    "dew_spread",
    "wind_mean_72h",
    "wind_min_24h",
    "calm_hours_24h",
    "calm_hours_72h",
    "temp_mean_72h",
    "temp_min_24h",
    "temp_max_24h",
    "temp_range_24h",
    "cold_hours_72h",
    "pressure_mean_72h",
    "pressure_change_72h",
    "humidity_mean_72h",
    "latitude",
    "longitude",
    "blh",
    "blh_mean_24h",
    "shortwave",
    "shortwave_sum_24h",
    "history_age",
    "pm_lag",
    "pm_mean_24",
    "pm_mean_48",
    "no2_lag",
    "no2_mean_24",
    "pm10_lag",
    "pm10_mean_24",
]
HISTORY_FEATURES = [
    "history_age",
    "pm_lag",
    "pm_mean_24",
    "pm_mean_48",
    "no2_lag",
    "no2_mean_24",
    "pm10_lag",
    "pm10_mean_24",
]

# Grupy cech do wyjaśniania wyniku: "temperatura" to nie tylko wartość z tej godziny,
# ale też jej średnia z doby i zmiana, więc przy sprawdzaniu "co jeśli" ruszamy je razem.
FEATURE_GROUPS: dict[str, dict] = {
    "temperature": {
        "label": "Temperatura",
        "unit": "°C",
        "primary": "temperature",
        "members": ["temperature", "temp_mean_24h", "temp_change_24h", "temp_mean_72h", "temp_min_24h",
                    "temp_max_24h", "temp_range_24h", "cold_hours_72h"],
    },
    "wind": {
        "label": "Wiatr",
        "unit": "km/h",
        "primary": "wind_speed",
        "members": ["wind_speed", "wind_mean_6h", "wind_mean_24h", "wind_mean_72h", "wind_min_24h",
                    "calm_hours_24h", "calm_hours_72h", "wind_dir_sin", "wind_dir_cos"],
    },
    "humidity": {
        "label": "Wilgotność",
        "unit": "%",
        "primary": "humidity",
        "members": ["humidity", "humidity_mean_24h", "humidity_mean_72h", "dew_spread"],
    },
    "pressure": {
        "label": "Ciśnienie",
        "unit": "hPa",
        "primary": "pressure",
        "members": ["pressure", "pressure_change_3h", "pressure_change_24h", "pressure_mean_72h",
                    "pressure_change_72h"],
    },
    "precipitation": {
        "label": "Opady",
        "unit": "mm",
        "primary": "precipitation",
        "members": ["precipitation", "precip_sum_24h"],
    },
    "cloud_cover": {
        "label": "Zachmurzenie",
        "unit": "%",
        "primary": "cloud_cover",
        "members": ["cloud_cover"],
    },
    "season": {
        "label": "Pora doby i roku",
        "unit": "",
        "primary": None,
        "members": ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "is_weekend", "heating_season"],
    },
    "history": {
        "label": "Stężenia z poprzednich dni",
        "unit": "",
        "primary": None,
        "members": ["history_age", "pm_lag", "pm_mean_24", "pm_mean_48", "no2_lag", "no2_mean_24",
                    "pm10_lag", "pm10_mean_24"],
    },
    "mixing": {
        "label": "Warstwa mieszania i słońce",
        "unit": "",
        "primary": None,
        "members": ["blh", "blh_mean_24h", "shortwave", "shortwave_sum_24h"],
    },
    "location": {
        "label": "Lokalizacja",
        "unit": "",
        "primary": None,
        "members": ["latitude", "longitude"],
    },
}

FEATURE_LABELS = {
    "temperature": "Temperatura",
    "humidity": "Wilgotność",
    "wind_speed": "Wiatr",
    "pressure": "Ciśnienie",
    "wind_dir_sin": "Kierunek wiatru (północ–południe)",
    "wind_dir_cos": "Kierunek wiatru (wschód–zachód)",
    "precipitation": "Opady",
    "cloud_cover": "Zachmurzenie",
    "hour_sin": "Godzina doby (sin)",
    "hour_cos": "Godzina doby (cos)",
    "doy_sin": "Dzień roku (sin)",
    "doy_cos": "Dzień roku (cos)",
    "is_weekend": "Weekend",
    "heating_season": "Sezon grzewczy",
    "wind_mean_6h": "Wiatr, średnia z 6 godz.",
    "wind_mean_24h": "Wiatr, średnia z doby",
    "temp_mean_24h": "Temperatura, średnia z doby",
    "temp_change_24h": "Zmiana temperatury w ciągu doby",
    "humidity_mean_24h": "Wilgotność, średnia z doby",
    "pressure_change_3h": "Zmiana ciśnienia w 3 godz.",
    "pressure_change_24h": "Zmiana ciśnienia w ciągu doby",
    "precip_sum_24h": "Opady z doby",
    "dew_spread": "Różnica temperatury i punktu rosy",
    "wind_mean_72h": "Wiatr, średnia z 3 dób",
    "wind_min_24h": "Wiatr, minimum z doby",
    "calm_hours_24h": "Godziny bezwietrzne w ciągu doby",
    "calm_hours_72h": "Godziny bezwietrzne w ciągu 3 dób",
    "temp_mean_72h": "Temperatura, średnia z 3 dób",
    "temp_min_24h": "Temperatura, minimum z doby",
    "temp_max_24h": "Temperatura, maksimum z doby",
    "temp_range_24h": "Rozpiętość temperatury w ciągu doby",
    "cold_hours_72h": "Godziny mroźne w ciągu 3 dób",
    "pressure_mean_72h": "Ciśnienie, średnia z 3 dób",
    "pressure_change_72h": "Zmiana ciśnienia w ciągu 3 dób",
    "humidity_mean_72h": "Wilgotność, średnia z 3 dób",
    "blh": "Wysokość warstwy mieszania",
    "blh_mean_24h": "Warstwa mieszania, średnia z doby",
    "shortwave": "Promieniowanie słoneczne",
    "shortwave_sum_24h": "Promieniowanie, suma z doby",
    "no2_lag": "NO₂ o tej samej porze z poprzedniej doby",
    "no2_mean_24": "NO₂, średnia z doby pomiarów",
    "pm10_lag": "PM10 o tej samej porze z poprzedniej doby",
    "pm10_mean_24": "PM10, średnia z doby pomiarów",
    "history_age": "Ile dni temu znamy pomiary (0 = brak)",
    "pm_lag": "PM2.5 o tej samej porze z poprzedniej doby",
    "pm_mean_24": "PM2.5, średnia z doby pomiarów",
    "pm_mean_48": "PM2.5, średnia z 2 dób pomiarów",
    "latitude": "Szerokość geograficzna",
    "longitude": "Długość geograficzna",
}

HEATING_MONTHS = {10, 11, 12, 1, 2, 3}
CALM_WIND = 7.0  # km/h
COLD_TEMP = 5.0  # °C


def _cyclic(values: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * values / period
    return np.sin(angle), np.cos(angle)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Feature table for an hourly frame (rows must be consecutive hours, sorted by time).

    Needs `time` and the four base columns; wind_direction, precipitation and cloud_cover
    are optional (missing ones are treated as unknown and filled later with medians).
    """
    time = pd.to_datetime(frame["time"])
    out = pd.DataFrame(index=frame.index)
    for name in BASE_FEATURES:
        out[name] = pd.to_numeric(frame[name], errors="coerce")

    column = frame.get("wind_direction")
    direction = (
        pd.to_numeric(column, errors="coerce")
        if column is not None
        else pd.Series(np.nan, index=frame.index)
    )
    sin, cos = _cyclic(direction.to_numpy(dtype=float), 360.0)
    out["wind_dir_sin"], out["wind_dir_cos"] = sin, cos

    for name in ("precipitation", "cloud_cover"):
        column = frame.get(name)
        out[name] = (
            pd.to_numeric(column, errors="coerce")
            if column is not None
            else pd.Series(np.nan, index=frame.index)
        )

    out["hour_sin"], out["hour_cos"] = _cyclic(time.dt.hour.to_numpy(dtype=float), 24.0)
    out["doy_sin"], out["doy_cos"] = _cyclic(time.dt.dayofyear.to_numpy(dtype=float), 366.0)
    out["is_weekend"] = (time.dt.dayofweek >= 5).astype(float)
    out["heating_season"] = time.dt.month.isin(HEATING_MONTHS).astype(float)

    def roll_mean(series: pd.Series, hours: int) -> pd.Series:
        return series.rolling(hours, min_periods=1).mean()

    out["wind_mean_6h"] = roll_mean(out["wind_speed"], 6)
    out["wind_mean_24h"] = roll_mean(out["wind_speed"], 24)
    out["temp_mean_24h"] = roll_mean(out["temperature"], 24)
    out["temp_change_24h"] = (out["temperature"] - out["temperature"].shift(24)).fillna(0.0)
    out["humidity_mean_24h"] = roll_mean(out["humidity"], 24)
    out["pressure_change_3h"] = (out["pressure"] - out["pressure"].shift(3)).fillna(0.0)
    out["pressure_change_24h"] = (out["pressure"] - out["pressure"].shift(24)).fillna(0.0)
    out["precip_sum_24h"] = out["precipitation"].fillna(0.0).rolling(24, min_periods=1).sum()

    temperature, wind, pressure, humidity = out["temperature"], out["wind_speed"], out["pressure"], out["humidity"]
    out["dew_spread"] = (100.0 - humidity) / 5.0  # przybliżona różnica temperatury i punktu rosy
    out["wind_mean_72h"] = roll_mean(wind, 72)
    out["wind_min_24h"] = wind.rolling(24, min_periods=1).min()
    calm = (wind < CALM_WIND).astype(float)
    out["calm_hours_24h"] = calm.rolling(24, min_periods=1).sum()
    out["calm_hours_72h"] = calm.rolling(72, min_periods=1).sum()
    out["temp_mean_72h"] = roll_mean(temperature, 72)
    out["temp_min_24h"] = temperature.rolling(24, min_periods=1).min()
    out["temp_max_24h"] = temperature.rolling(24, min_periods=1).max()
    out["temp_range_24h"] = out["temp_max_24h"] - out["temp_min_24h"]
    out["cold_hours_72h"] = (temperature < COLD_TEMP).astype(float).rolling(72, min_periods=1).sum()
    out["pressure_mean_72h"] = roll_mean(pressure, 72)
    out["pressure_change_72h"] = (pressure - pressure.shift(72)).fillna(0.0)
    out["humidity_mean_72h"] = roll_mean(humidity, 72)
    for name in ("latitude", "longitude"):  # położenie stacji; brak = wartość typowa (mediana)
        column = frame.get(name)
        out[name] = pd.to_numeric(column, errors="coerce") if column is not None else np.nan
    for source, target in (("boundary_layer_height", "blh"), ("shortwave_radiation", "shortwave")):
        column = frame.get(source)
        out[target] = pd.to_numeric(column, errors="coerce") if column is not None else np.nan
    out["blh_mean_24h"] = out["blh"].rolling(24, min_periods=6).mean()
    out["shortwave_sum_24h"] = out["shortwave"].rolling(24, min_periods=6).sum()
    for name in HISTORY_FEATURES:  # pomiary z poprzednich dni; brak = wiek 0 i wartości typowe
        column = frame.get(name)
        if column is not None:
            out[name] = pd.to_numeric(column, errors="coerce")
        else:
            out[name] = 0.0 if name == "history_age" else np.nan
    return out[FEATURES]


def history_tables(data: pd.DataFrame | pd.Series) -> dict[int, pd.DataFrame]:
    """Stężenia sprzed 1 i 2 dób dla każdej godziny.

    `data`: serie godzinowe bez luk w indeksie. Seria PM2.5 albo ramka z kolumnami pm2_5 oraz
    opcjonalnie no2 i pm10. Wiek 1 to prognoza na dziś (znamy wczorajsze pomiary), wiek 2 na jutro.
    """
    if isinstance(data, pd.Series):
        data = data.to_frame("pm2_5")
    nan = pd.Series(np.nan, index=data.index)
    tables = {}
    for age in (1, 2):
        shifted = data["pm2_5"].shift(24 * age)
        table = {
            "pm_lag": shifted,
            "pm_mean_24": shifted.rolling(24, min_periods=12).mean(),
            "pm_mean_48": shifted.rolling(48, min_periods=24).mean(),
        }
        for source, prefix in (("no2", "no2"), ("pm10", "pm10")):
            values = data[source].shift(24 * age) if source in data else nan
            table[f"{prefix}_lag"] = values
            table[f"{prefix}_mean_24"] = values.rolling(24, min_periods=12).mean()
        tables[age] = pd.DataFrame(table, index=data.index)
    return tables


def fill_missing(features: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    """Replace remaining gaps with training medians (neutral values for the model)."""
    filled = features.copy()
    for name in filled.columns:
        if filled[name].isna().any():
            filled[name] = filled[name].fillna(medians.get(name, 0.0))
    return filled


def row_from_values(
    values: dict[str, float | None],
    features: list[str],
    medians: dict[str, float],
    when,
) -> pd.DataFrame:
    """One-row feature table from manually entered weather.

    The four base values are given; wind direction, precipitation and cloud cover are used
    if provided, otherwise median. Averages and changes from the previous hours are unknown
    for a single reading, so they are set to "no change" (equal to the current value).
    """
    temperature = float(values["temperature"])
    humidity = float(values["humidity"])
    wind = float(values["wind_speed"])
    pressure = float(values["pressure"])

    def optional(name: str) -> float:
        value = values.get(name)
        return float(value) if value is not None else float(medians.get(name, 0.0))

    direction = values.get("wind_direction")
    if direction is not None:
        wd_sin, wd_cos = np.sin(np.deg2rad(direction)), np.cos(np.deg2rad(direction))
    else:
        wd_sin, wd_cos = medians.get("wind_dir_sin", 0.0), medians.get("wind_dir_cos", 0.0)

    hour_sin, hour_cos = _cyclic(np.array([float(when.hour)]), 24.0)
    doy = when.timetuple().tm_yday
    doy_sin, doy_cos = _cyclic(np.array([float(doy)]), 366.0)
    precipitation_given = values.get("precipitation") is not None
    precipitation = optional("precipitation")
    precip_sum_24h = precipitation if precipitation_given else float(medians.get("precip_sum_24h", 0.0))

    row = {
        "temperature": temperature,
        "humidity": humidity,
        "wind_speed": wind,
        "pressure": pressure,
        "wind_dir_sin": float(wd_sin),
        "wind_dir_cos": float(wd_cos),
        "precipitation": precipitation,
        "cloud_cover": optional("cloud_cover"),
        "hour_sin": float(hour_sin[0]),
        "hour_cos": float(hour_cos[0]),
        "doy_sin": float(doy_sin[0]),
        "doy_cos": float(doy_cos[0]),
        "is_weekend": 1.0 if when.weekday() >= 5 else 0.0,
        "heating_season": 1.0 if when.month in HEATING_MONTHS else 0.0,
        "wind_mean_6h": wind,
        "wind_mean_24h": wind,
        "temp_mean_24h": temperature,
        "temp_change_24h": 0.0,
        "humidity_mean_24h": humidity,
        "pressure_change_3h": 0.0,
        "pressure_change_24h": 0.0,
        "precip_sum_24h": precip_sum_24h,
        "dew_spread": (100.0 - humidity) / 5.0,
        "wind_mean_72h": wind,
        "wind_min_24h": wind,
        "calm_hours_24h": 24.0 if wind < CALM_WIND else 0.0,
        "calm_hours_72h": 72.0 if wind < CALM_WIND else 0.0,
        "temp_mean_72h": temperature,
        "temp_min_24h": temperature,
        "temp_max_24h": temperature,
        "temp_range_24h": 0.0,
        "cold_hours_72h": 72.0 if temperature < COLD_TEMP else 0.0,
        "pressure_mean_72h": pressure,
        "pressure_change_72h": 0.0,
        "humidity_mean_72h": humidity,
        "latitude": optional("latitude"),
        "longitude": optional("longitude"),
        "history_age": 0.0,
    }
    return pd.DataFrame([[row.get(name, medians.get(name, 0.0)) for name in features]], columns=features)
