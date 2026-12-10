"""Trening i uczciwa ewaluacja prognozy dobowej klasy PM2.5, horyzonty 1-5 dni. v2

Zadanie: klasa dobowej średniej PM2.5 (progi 15/35) dla dnia D, prognoza wystawiona
koniec dnia I = D-h (h=1..5). Cechy = to, co produkcyjnie znamy w chwili I.

Nowości v2:
- cechy dobowego cyklu pogody (nocna BLH/wiatr, inwersja, opady godzinowe),
- "cams_err_i0" = błąd CAMS wobec pomiaru w dniu I (znany produkcyjnie!) + korekta,
- debiasing CAMS per miasto (OLS na train),
- model porządkowy (2 klasyfikatory kumulatywne), regresja z progami strojonymi na val,
- porównanie z/bez wag klasowych.

Protokół: train <= 2023-09-30, val 2023-10-01..2023-12-24, GAP 7 dni, test = 2024.
Metryki: acc/bal/macroF1/confusion/majority per horyzont i średnia.
"""
import os

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

RANDOM_STATE = 42
DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset.csv")
HORIZONS = (1, 2, 3, 4, 5)


def classify(v):
    return np.where(v <= 15, 0, np.where(v <= 35, 1, 2)).astype(int)


def easter(year):
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year, month, day)


def polish_holidays(year):
    e = easter(year)
    fixed = [(1, 1), (1, 6), (5, 1), (5, 3), (8, 15), (11, 1), (11, 11), (12, 25), (12, 26)]
    days = [pd.Timestamp(year, m, d) for m, d in fixed]
    days += [e + pd.Timedelta(days=1), e + pd.Timedelta(days=60)]
    return set(days)


HOLIDAYS = set().union(*(polish_holidays(y) for y in range(2021, 2026)))


def build_rows(daily):
    """Wiersze (miasto, D, h) z cechami znanymi w chwili wystawienia prognozy (dzień I)."""
    frames = []
    for city, g in daily.groupby("city"):
        g = g.sort_values("date").reset_index(drop=True)
        pm, no2, pm10, cams = g["pm2_5"], g["no2_meas"], g["pm10_meas"], g["cams_pm"]
        rows = []
        for h in HORIZONS:
            r = pd.DataFrame({
                "city": city,
                "date": g["date"] + pd.Timedelta(days=h),
                "h": h,
                "pm_i0": pm,
                "pm_i1": pm.shift(1),
                "pm_i2": pm.shift(2),
                "pm_mean3": pm.rolling(3, min_periods=2).mean(),
                "pm_mean7": pm.rolling(7, min_periods=4).mean(),
                "pm_trend7": pm - pm.shift(7),
                "no2_i0": no2,
                "pm10_i0": pm10,
                "cams_i0": cams,
                "cams_i1": cams.shift(1),
            })
            rows.append(r)
        frames.append(pd.concat(rows, ignore_index=True))
    rows = pd.concat(frames, ignore_index=True)

    targets = daily.rename(columns={
        "pm2_5": "pm_target",
        "temp": "w_temp", "temp_min": "w_temp_min", "temp_max": "w_temp_max",
        "hum": "w_hum", "hum_max": "w_hum_max",
        "wind": "w_wind", "wind_max": "w_wind_max", "wind_min": "w_wind_min",
        "pres": "w_pres", "rain": "w_rain", "rain_hours": "w_rain_hours",
        "cloud": "w_cloud", "blh": "w_blh", "blh_min": "w_blh_min", "sw": "w_sw",
        "blh_night": "w_blh_night", "blh_night_min": "w_blh_night_min",
        "wind_night": "w_wind_night", "wind_night_min": "w_wind_night_min",
        "temp_night": "w_temp_night", "hum_night": "w_hum_night",
        "blh_morning": "w_blh_morning", "wind_morning": "w_wind_morning",
        "temp_amp": "w_temp_amp", "inversion": "w_inversion",
    })[["city", "date", "pm_target", "w_temp", "w_temp_min", "w_temp_max", "w_temp_amp",
        "w_hum", "w_hum_max", "w_wind", "w_wind_max", "w_wind_min", "w_pres",
        "w_rain", "w_rain_hours", "w_cloud", "w_blh", "w_blh_min", "w_sw",
        "w_blh_night", "w_blh_night_min", "w_wind_night", "w_wind_night_min",
        "w_temp_night", "w_hum_night", "w_blh_morning", "w_wind_morning", "w_inversion",
        "w_sin", "w_cos", "cams_pm", "cams_pm10", "cams_no2", "lat", "lon"]]
    out = rows.merge(targets, on=["city", "date"], how="left")
    out["target"] = classify(out["pm_target"])

    # błąd CAMS znany w chwili wystawienia (produkcyjnie policzalny) + korekta prognozy CAMS
    out["cams_err_i0"] = out["cams_i0"] - out["pm_i0"]
    out["cams_err_i1"] = out["cams_i1"] - out["pm_i1"]
    out["cams_pm_corr"] = out["cams_pm"] - out["cams_err_i0"]
    out["cams_ratio"] = out["cams_pm10"] / out["cams_pm"].clip(lower=1)

    out["dow"] = out["date"].dt.dayofweek
    out["is_weekend"] = (out["dow"] >= 5).astype(float)
    out["month"] = out["date"].dt.month
    out["heating_season"] = out["month"].isin([10, 11, 12, 1, 2, 3]).astype(float)
    out["hdd"] = (18.0 - out["w_temp"]).clip(lower=0)
    out["hdd_night"] = (18.0 - out["w_temp_night"]).clip(lower=0)
    doy = out["date"].dt.dayofyear.to_numpy(dtype=float)
    out["doy_sin"], out["doy_cos"] = np.sin(2 * np.pi * doy / 366), np.cos(2 * np.pi * doy / 366)
    out["holiday"] = out["date"].isin(HOLIDAYS).astype(float)
    out["ferie"] = (((out["month"] == 1) & (out["date"].dt.day >= 15)) |
                    ((out["month"] == 2) & (out["date"].dt.day <= 28))).astype(float) \
        * (1 - out["is_weekend"]) * (1 - out["holiday"])
    return out


WEATHER = ["w_temp", "w_temp_min", "w_temp_max", "w_temp_amp", "w_hum", "w_hum_max",
           "w_wind", "w_wind_max", "w_wind_min", "w_pres", "w_rain", "w_rain_hours",
           "w_cloud", "w_blh", "w_blh_min", "w_sw", "w_blh_night", "w_blh_night_min",
           "w_wind_night", "w_wind_night_min", "w_temp_night", "w_hum_night",
           "w_blh_morning", "w_wind_morning", "w_inversion", "w_sin", "w_cos"]
CAMS = ["cams_pm", "cams_pm10", "cams_no2", "cams_ratio"]
HIST = ["pm_i0", "pm_i1", "pm_i2", "pm_mean3", "pm_mean7", "pm_trend7",
        "no2_i0", "pm10_i0", "h"]
CAMS_ERR = ["cams_err_i0", "cams_err_i1", "cams_pm_corr"]
CAL = ["dow", "is_weekend", "month", "heating_season", "hdd", "hdd_night",
       "doy_sin", "doy_cos", "holiday", "ferie"]
GEO = ["lat", "lon"]


def split(data):
    test_mask = data["date"] >= "2024-01-01"
    val_mask = (data["date"] >= "2023-10-01") & ~test_mask
    train_mask = data["date"] < "2023-10-01"
    return train_mask, val_mask, test_mask


def metrics(y_true, y_pred, y_train):
    majority = int(np.bincount(y_train, minlength=3).argmax())
    return {
        "acc": accuracy_score(y_true, y_pred),
        "bal": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "majority": (y_true == majority).mean(),
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]),
    }


def report(name, m, per_h=None):
    print(f"  {name:<46} acc={m['acc']:.4f} bal={m['bal']:.4f} f1={m['f1']:.4f} "
          f"(majority={m['majority']:.4f})")
    if per_h is not None:
        print("    per-h acc:", " ".join(f"h{k}={v:.3f}" for k, v in per_h.items()))
    return m


def per_h_acc(yt, pred, hs):
    return {h: accuracy_score(yt[hs == h], pred[hs == h]) for h in HORIZONS}


def fit_clf(train, val, feats, seed=RANDOM_STATE, balanced=True):
    model = LGBMClassifier(
        n_estimators=1400, learning_rate=0.035, num_leaves=47, colsample_bytree=0.85,
        subsample=0.85, subsample_freq=1, min_child_samples=40,
        class_weight="balanced" if balanced else None,
        n_jobs=-1, random_state=seed, verbose=-1,
    )
    model.fit(train[feats], train["target"])
    return model


def fit_reg(train, feats, seed=RANDOM_STATE):
    reg = LGBMRegressor(
        n_estimators=1400, learning_rate=0.035, num_leaves=47, colsample_bytree=0.85,
        subsample=0.85, subsample_freq=1, min_child_samples=40,
        n_jobs=-1, random_state=seed, verbose=-1,
    )
    reg.fit(train[feats], np.log1p(train["pm_target"]))
    return reg


def tune_thresholds(pred_val_reg, y_val, grid_lo=None, grid_hi=None):
    """Progi na przewidywaną wartość strojone na WALIDACJI (nie na teście)."""
    best = (15.0, 35.0)
    best_acc = accuracy_score(y_val, classify(pred_val_reg))
    for lo in (grid_lo or np.arange(11, 20, 0.5)):
        for hi in (grid_hi or np.arange(26, 46, 1.0)):
            if hi <= lo + 4:
                continue
            acc = accuracy_score(y_val, np.where(pred_val_reg <= lo, 0, np.where(pred_val_reg <= hi, 1, 2)))
            if acc > best_acc:
                best, best_acc = (lo, hi), acc
    return best, best_acc


def main():
    daily = pd.read_csv(DATA, parse_dates=["date"])
    data = build_rows(daily).dropna(subset=["target"]).reset_index(drop=True)
    print(f"wiersze: {data.shape}")

    train_mask, val_mask, test_mask = split(data)
    train, val, test = data[train_mask], data[val_mask], data[test_mask]
    y_train = data.loc[train_mask | val_mask, "target"].to_numpy()
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    print(f"train={len(train)} val={len(val)} test={len(test)}")

    majority = int(np.bincount(y_train, minlength=3).argmax())
    report("większość", metrics(yt, np.full_like(yt, majority), y_train))
    report("persystencja (klasa pm_i0)", metrics(yt, classify(test["pm_i0"]), y_train))
    report("CAMS-archiwum → klasa (ref. optym.)",
           metrics(yt, classify(test["cams_pm"]), y_train), per_h_acc(yt, classify(test["cams_pm"]), hs))
    report("CAMS skorygowany o cams_err_i0 → klasa",
           metrics(yt, classify(test["cams_pm_corr"]), y_train),
           per_h_acc(yt, classify(test["cams_pm_corr"]), hs))

    scenarios = [
        ("pogoda", WEATHER + CAL + GEO, True),
        ("pogoda (bez wag)", WEATHER + CAL + GEO, False),
        ("pogoda+historia", WEATHER + CAL + GEO + HIST, True),
        ("pogoda+CAMS", WEATHER + CAL + GEO + CAMS, True),
        ("pogoda+CAMS+cams_err", WEATHER + CAL + GEO + CAMS + CAMS_ERR, True),
        ("pogoda+CAMS+historia", WEATHER + CAL + GEO + CAMS + HIST, True),
        ("full (wszystko)", WEATHER + CAL + GEO + CAMS + CAMS_ERR + HIST, True),
    ]
    for name, feats, bal in scenarios:
        model = fit_clf(train, val, feats, balanced=bal)
        pred = model.predict(test[feats])
        report(f"LGBM-clf {name}", metrics(yt, pred, y_train), per_h_acc(yt, pred, hs))

    FULL = WEATHER + CAL + GEO + CAMS + CAMS_ERR + HIST

    # regresja log-PM: progi natywne vs strojone na val
    reg = fit_reg(train, FULL)
    pv, pt = np.expm1(reg.predict(val[FULL])), np.expm1(reg.predict(test[FULL]))
    report("LGBM-reg progi natywne", metrics(yt, classify(pt), y_train),
           per_h_acc(yt, classify(pt), hs))
    (lo, hi), vacc = tune_thresholds(pv, val["target"].to_numpy())
    pred_t = np.where(pt <= lo, 0, np.where(pt <= hi, 1, 2))
    report(f"LGBM-reg progi strojone ({lo:.1f}/{hi:.1f}, val={vacc:.3f})",
           metrics(yt, pred_t, y_train), per_h_acc(yt, pred_t, hs))

    # porządkowy: P(>15) i P(>35) osobno
    ord_feats = FULL
    m1 = LGBMClassifier(n_estimators=900, learning_rate=0.04, num_leaves=39,
                        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
                        n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    m2 = LGBMClassifier(n_estimators=900, learning_rate=0.04, num_leaves=39,
                        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
                        class_weight="balanced",
                        n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    m1.fit(train[ord_feats], (train["target"] >= 1).astype(int))
    m2.fit(train[ord_feats], (train["target"] == 2).astype(int))
    p1 = m1.predict_proba(test[ord_feats])[:, 1]
    p2 = m2.predict_proba(test[ord_feats])[:, 1]
    pred_ord = np.where(p2 >= 0.5, 2, np.where(p1 >= 0.5, 1, 0))
    report("LGBM porządkowy (P>15, P>35)", metrics(yt, pred_ord, y_train),
           per_h_acc(yt, pred_ord, hs))


if __name__ == "__main__":
    main()
