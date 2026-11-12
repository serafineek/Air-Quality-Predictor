"""Air quality classes and the PM2.5 thresholds used across the application."""

CLASS_KEYS = ["good", "moderate", "hazardous"]
CLASS_LABELS = ["Dobry", "Umiarkowany", "Niebezpieczny"]

# Progi dla PM2.5 w µg/m³ (uproszczenie na potrzeby projektu):
# 15 = zalecana dobowa wartość WHO, 35 = dobowa norma US EPA.
PM25_GOOD_MAX = 15.0
PM25_MODERATE_MAX = 35.0


def classify_pm25(value: float | None) -> int | None:
    """Return the class index (0 good, 1 moderate, 2 hazardous) for a PM2.5 value."""
    if value is None or value != value:  # None or NaN
        return None
    if value <= PM25_GOOD_MAX:
        return 0
    if value <= PM25_MODERATE_MAX:
        return 1
    return 2


def level_payload(index: int | None) -> dict | None:
    """Describe a class index for API responses."""
    if index is None:
        return None
    return {"index": index, "key": CLASS_KEYS[index], "label": CLASS_LABELS[index]}
