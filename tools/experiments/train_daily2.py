"""Iteracja 2 prognozy dobowej klasy PM2.5 (h=1..5) — na rozszerzonym zbiorze (EEA 2016+).

Nowe dzwigni wzgledem train_daily.py (v2):
- cechy miedzymiastowe (regionalne tlo PM, miasto nawietrzne wg prognozy wiatru na dzien D),
- debiasing CAMS per (miasto, miesiac) liczony WYLACZNIE na treningu,
- specjalisci per horyzont (5 osobnych modeli),
- ansambl: glosowanie klasyfikator+regresja+porzadkowy, stacking (meta-LR na walidacji),
- strojenie hiperparametrow na walidacji, finalny refit na train+val.

Protokol bez zmian: train <= 2023-09-30, val 2023-10..12, test = 2024. Bez wycieku:
wszystkie statystyki (debias, strojenie, meta-model) z danych przed 2024.

Uruchomienie: DAILY_CSV=/app/data/daily_dataset_ext.csv python /tmp/train_daily2.py
"""
import os
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

RANDOM_STATE = 42
DATA = os.environ.get("DAILY_CSV", "/app/data/daily_dataset_ext.csv")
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


HOLIDAYS = set().union(*(polish_holidays(y) for y in range(2015, 2026)))


def bearing(lat1, lon1, lat2, lon2):
    """Namiar z (lat1,lon1) na (lat2,lon2) w stopniach (0=N, 90=E)."""
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def ang_diff(a, b):
    return np.abs(((a - b) + 180) % 360 - 180)


def build_rows(daily):
    """Wiersze (miasto, D, h); lagi/scrolling po pelnym kalendrzu (reindex per miasto)."""
    cities = {}
    for city, g in daily.groupby("city"):
        g = g.sort_values("date").drop_duplicates("date").set_index("date")
        full = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full)
        g.index.name = "date"
        g["city"] = city
        cities[city] = g

    # ---- cechy miedzymiastowe w dniu wystawienia I (znane produkcyjnie) ----
    pm_frame = pd.DataFrame({c: g["pm2_5"] for c, g in cities.items()})
    cams_frame = pd.DataFrame({c: g["cams_pm"] for c, g in cities.items()})

    frames = []
    for city, g in cities.items():
        g = g.reset_index()
        pm, no2, pm10, cams = g["pm2_5"], g["no2_meas"], g["pm10_meas"], g["cams_pm"]
        oth = [c for c in cities if c != city]
        oth_pm = pm_frame[oth].reindex(g["date"])
        oth_cams = cams_frame[oth].reindex(g["date"])
        base = pd.DataFrame({
            "city": city, "date": g["date"],
            "pm_i0": pm, "pm_i1": pm.shift(1), "pm_i2": pm.shift(2),
            "pm_mean3": pm.rolling(3, min_periods=2).mean(),
            "pm_mean7": pm.rolling(7, min_periods=4).mean(),
            "pm_trend7": pm - pm.shift(7),
            "no2_i0": no2, "pm10_i0": pm10,
            "cams_i0": cams, "cams_i1": cams.shift(1),
            "oth_pm_mean_i0": oth_pm.mean(axis=1).to_numpy(),
            "oth_pm_max_i0": oth_pm.max(axis=1).to_numpy(),
            "oth_pm_min_i0": oth_pm.min(axis=1).to_numpy(),
            "oth_pm_haz_i0": (oth_pm > 35).sum(axis=1).to_numpy(),
        })
        base["pm_regional_gap_i0"] = base["pm_i0"] - base["oth_pm_mean_i0"]
        rows = [base.assign(h=h, date=base["date"] + pd.Timedelta(days=h)) for h in HORIZONS]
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

    out["cams_err_i0"] = out["cams_i0"] - out["pm_i0"]
    out["cams_err_i1"] = out["cams_i1"] - out["pm_i1"]
    out["cams_pm_corr"] = out["cams_pm"] - out["cams_err_i0"]
    out["cams_ratio"] = out["cams_pm10"] / out["cams_pm"].clip(lower=1)

    # ---- miasto nawietrzne dla dnia D (prognoza kierunku wiatru na D znana w I) ----
    coords = {c: (float(g["lat"].dropna().iloc[0]), float(g["lon"].dropna().iloc[0]))
              for c, g in daily.groupby("city")}
    wind_from = (np.degrees(np.arctan2(-out["w_sin"], -out["w_cos"])) + 360) % 360
    up_pm, up_cams, oth_cams_d = [], [], []
    pm_lookup = {c: s for c, s in pm_frame.items()}
    cams_lookup = {c: s for c, s in cams_frame.items()}
    issue_date = out["date"] - pd.to_timedelta(out["h"], unit="D")
    for i in range(len(out)):
        c = out["city"].iat[i]
        others = [o for o in coords if o != c]
        brg = {o: bearing(*coords[c], *coords[o]) for o in others}
        diffs = {o: ang_diff(brg[o], wind_from.iat[i]) for o in others}
        up = min(diffs, key=diffs.get)
        d_i = issue_date.iat[i]
        if diffs[up] <= 60:
            try:
                up_pm.append(pm_lookup[up].get(d_i, np.nan))
            except KeyError:
                up_pm.append(np.nan)
            try:
                up_cams.append(cams_lookup[up].get(out["date"].iat[i], np.nan))
            except KeyError:
                up_cams.append(np.nan)
        else:
            up_pm.append(np.nan)
            up_cams.append(np.nan)
        vals = [cams_lookup[o].get(out["date"].iat[i], np.nan) for o in others]
        oth_cams_d.append(np.nanmean(vals) if vals else np.nan)
    out["upwind_pm_i0"] = up_pm
    out["upwind_cams_d"] = up_cams
    out["oth_cams_d"] = oth_cams_d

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
SPATIAL = ["oth_pm_mean_i0", "oth_pm_max_i0", "oth_pm_min_i0", "oth_pm_haz_i0",
           "pm_regional_gap_i0", "upwind_pm_i0", "upwind_cams_d", "oth_cams_d"]
DEBIAS = ["cams_pm_deb"]

V2_FULL = WEATHER + CAL + GEO + CAMS + CAMS_ERR + HIST


def add_debias(data, fit_mask):
    """Sredni blad CAMS (cams - pomiar) per (miasto, miesiac) z danych fit_mask;
    cams_pm_deb = cams_pm - bias. Statystyki wylacznie z okresu fit_mask."""
    fit = data.loc[fit_mask & data["pm_i0"].notna()]
    bias_cm = fit.groupby(["city", "month"])["cams_err_i0"].mean().rename("bias_cm")
    bias_c = fit.groupby("city")["cams_err_i0"].mean().rename("bias_c")
    bias_all = float(fit["cams_err_i0"].mean())
    data = data.merge(bias_cm, on=["city", "month"], how="left")
    data = data.merge(bias_c, on="city", how="left")
    data["bias_cm"] = data["bias_cm"].fillna(data["bias_c"]).fillna(bias_all)
    data["cams_pm_deb"] = data["cams_pm"] - data["bias_cm"]
    return data.drop(columns=["bias_c"])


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
          f"(majority={m['majority']:.4f})", flush=True)
    if per_h is not None:
        print("    per-h acc:", " ".join(f"h{k}={v:.3f}" for k, v in per_h.items()))
    return m


def per_h_acc(yt, pred, hs):
    return {h: accuracy_score(yt[hs == h], pred[hs == h]) for h in HORIZONS}


def fit_clf(train, feats, seed=RANDOM_STATE, balanced=True, **kw):
    params = dict(n_estimators=1400, learning_rate=0.035, num_leaves=47,
                  colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
                  min_child_samples=40, class_weight="balanced" if balanced else None,
                  n_jobs=-1, random_state=seed, verbose=-1)
    params.update(kw)
    model = LGBMClassifier(**params)
    model.fit(train[feats], train["target"])
    return model


def fit_reg(train, feats, seed=RANDOM_STATE):
    reg = LGBMRegressor(n_estimators=1400, learning_rate=0.035, num_leaves=47,
                        colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
                        min_child_samples=40, n_jobs=-1, random_state=seed, verbose=-1)
    reg.fit(train[feats], np.log1p(train["pm_target"]))
    return reg


def tune_thresholds(pred_val_reg, y_val):
    best = (15.0, 35.0)
    best_acc = accuracy_score(y_val, classify(pred_val_reg))
    for lo in np.arange(11, 20, 0.5):
        for hi in np.arange(26, 46, 1.0):
            if hi <= lo + 4:
                continue
            acc = accuracy_score(y_val, np.where(pred_val_reg <= lo, 0,
                                                 np.where(pred_val_reg <= hi, 1, 2)))
            if acc > best_acc:
                best, best_acc = (lo, hi), acc
    return best, best_acc


def fit_ordinal(train, feats):
    m1 = LGBMClassifier(n_estimators=900, learning_rate=0.04, num_leaves=39,
                        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
                        n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    m2 = LGBMClassifier(n_estimators=900, learning_rate=0.04, num_leaves=39,
                        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
                        class_weight="balanced",
                        n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    m1.fit(train[feats], (train["target"] >= 1).astype(int))
    m2.fit(train[feats], (train["target"] == 2).astype(int))
    return m1, m2


def ordinal_proba(m1, m2, X):
    p1 = m1.predict_proba(X)[:, 1]
    p2 = m2.predict_proba(X)[:, 1]
    p0 = np.clip(1 - p1, 0, 1)
    p_mid = np.clip(p1 - p2, 0, 1)
    p_hi = np.clip(p2, 0, 1)
    return np.column_stack([p0, p_mid, p_hi])


def reg_proba(pred_reg, lo, hi, scale=6.0):
    """Miekkie prawdopodobienstwa klas z regresji: odleglosc od progow (heurystyka)."""
    z1 = np.clip((pred_reg - lo) / scale, -4, 4)
    z2 = np.clip((pred_reg - hi) / scale, -4, 4)
    p1 = 1 / (1 + np.exp(-z1))
    p2 = 1 / (1 + np.exp(-z2))
    return np.column_stack([1 - p1, p1 - p2, p2])


def main():
    t0 = time.perf_counter()
    daily = pd.read_csv(DATA, parse_dates=["date"])
    data = build_rows(daily).dropna(subset=["target"]).reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    data = add_debias(data, train_mask)  # debias TYLKO z treningu
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, val, test = data[train_mask], data[val_mask], data[test_mask]
    y_train = data.loc[train_mask | val_mask, "target"].to_numpy()
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    print(f"wiersze: {data.shape}  train={len(train)} val={len(val)} test={len(test)}",
          flush=True)

    majority = int(np.bincount(y_train, minlength=3).argmax())
    report("wiekszosc", metrics(yt, np.full_like(yt, majority), y_train))
    report("persystencja (klasa pm_i0)", metrics(yt, classify(test["pm_i0"]), y_train))
    report("CAMS-archiwum -> klasa (ref. optym.)",
           metrics(yt, classify(test["cams_pm"]), y_train))
    report("CAMS skorygowany o cams_err_i0",
           metrics(yt, classify(test["cams_pm_corr"]), y_train))
    report("CAMS z debiasem (miasto,miesiac)",
           metrics(yt, classify(test["cams_pm_deb"]), y_train))

    scenarios = [
        ("v2-full (referencja)", V2_FULL),
        ("v2-full + miedzymiastowe", V2_FULL + SPATIAL),
        ("v2-full + debias", V2_FULL + DEBIAS),
        ("FULL2 (wszystko)", V2_FULL + SPATIAL + DEBIAS),
    ]
    fitted = {}
    for name, feats in scenarios:
        model = fit_clf(train, feats)
        pred = model.predict(test[feats])
        report(f"LGBM-clf {name}", metrics(yt, pred, y_train), per_h_acc(yt, pred, hs))
        fitted[name] = (model, feats)

    FULL2 = V2_FULL + SPATIAL + DEBIAS

    # ---- regresja z progami strojonymi na val ----
    reg = fit_reg(train, FULL2)
    pv, pt = np.expm1(reg.predict(val[FULL2])), np.expm1(reg.predict(test[FULL2]))
    report("LGBM-reg progi natywne", metrics(yt, classify(pt), y_train))
    (lo, hi), vacc = tune_thresholds(pv, val["target"].to_numpy())
    pred_t = np.where(pt <= lo, 0, np.where(pt <= hi, 1, 2))
    report(f"LGBM-reg progi strojone ({lo:.1f}/{hi:.1f}, val={vacc:.3f})",
           metrics(yt, pred_t, y_train), per_h_acc(yt, pred_t, hs))

    # ---- porzadkowy ----
    m1, m2 = fit_ordinal(train, FULL2)
    prob_ord = ordinal_proba(m1, m2, test[FULL2])
    pred_ord = prob_ord.argmax(axis=1)
    report("LGBM porzadkowy", metrics(yt, pred_ord, y_train), per_h_acc(yt, pred_ord, hs))

    # ---- specjalisci per horyzont ----
    pred_spec = np.full(len(test), -1)
    for h in HORIZONS:
        tr_h = train[train["h"] == h]
        feats_h = [f for f in FULL2 if f != "h"]
        m_h = fit_clf(tr_h, feats_h)
        mask = (hs == h)
        pred_spec[mask] = m_h.predict(test.loc[mask, feats_h])
    report("LGBM specjalisci per-h", metrics(yt, pred_spec, y_train),
           per_h_acc(yt, pred_spec, hs))

    # ---- ansambl: srednia miekkich prawdopodobienstw clf+reg+ord ----
    clf_model = fitted["FULL2 (wszystko)"][0]
    prob_clf = clf_model.predict_proba(test[FULL2])
    prob_reg = reg_proba(pt, lo, hi)
    prob_ens = (prob_clf + prob_reg + prob_ord) / 3
    pred_ens = prob_ens.argmax(axis=1)
    report("ansambl clf+reg+ord (srednia P)", metrics(yt, pred_ens, y_train),
           per_h_acc(yt, pred_ens, hs))

    # ---- stacking: meta-LR na prawdopodobienstwach z VAL ----
    prob_clf_v = fitted["FULL2 (wszystko)"][0].predict_proba(val[FULL2])
    prob_ord_v = ordinal_proba(m1, m2, val[FULL2])
    prob_reg_v = reg_proba(pv, lo, hi)
    stack_v = np.column_stack([prob_clf_v, prob_ord_v, prob_reg_v, val["h"]])
    stack_t = np.column_stack([prob_clf, prob_ord, prob_reg, test["h"]])
    meta = LogisticRegression(C=1.0, max_iter=2000)
    meta.fit(stack_v, val["target"])
    pred_stack = meta.predict(stack_t)
    report("stacking (meta-LR na val)", metrics(yt, pred_stack, y_train),
           per_h_acc(yt, pred_stack, hs))

    # ---- lekkie strojenie hiperparametrow na val (clf, FULL2) ----
    grid = [
        dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30),
        dict(num_leaves=63, learning_rate=0.03, n_estimators=1800, min_child_samples=60),
        dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40),
        dict(num_leaves=95, learning_rate=0.025, n_estimators=2200, min_child_samples=80),
        dict(num_leaves=31, learning_rate=0.03, n_estimators=2600, min_child_samples=20),
    ]
    best_acc, best_kw = -1, None
    for kw in grid:
        m = fit_clf(train, FULL2, **kw)
        acc = accuracy_score(val["target"], m.predict(val[FULL2]))
        print(f"    val: {kw} -> acc={acc:.4f}", flush=True)
        if acc > best_acc:
            best_acc, best_kw = acc, kw
    print(f"  najlepsze na val: acc={best_acc:.4f} {best_kw}")

    # ---- FINAL: refit na train+val z najlepszymi parametrami, test nietkniety ----
    trainval = data[train_mask | val_mask]
    final = fit_clf(trainval, FULL2, **best_kw)
    pred_final = final.predict(test[FULL2])
    m = report("FINAL clf trainval strojony", metrics(yt, pred_final, y_train),
               per_h_acc(yt, pred_final, hs))
    print("  macierz pomylek (wiersz=prawda):\n", m["cm"])
    imp = pd.Series(final.feature_importances_, index=FULL2).sort_values(ascending=False)
    print("  top-15 cech:", imp.head(15).to_dict())

    # finalny ansambl na trainval (clf+reg+ord, te same receptury)
    reg_f = fit_reg(trainval, FULL2)
    pt_f = np.expm1(reg_f.predict(test[FULL2]))
    pv_f = np.expm1(reg_f.predict(val[FULL2]))
    (lo2, hi2), _ = tune_thresholds(pv_f, val["target"].to_numpy())
    m1f, m2f = fit_ordinal(trainval, FULL2)
    prob_ens_f = (final.predict_proba(test[FULL2])
                  + reg_proba(pt_f, lo2, hi2)
                  + ordinal_proba(m1f, m2f, test[FULL2])) / 3
    pred_ens_f = prob_ens_f.argmax(axis=1)
    m = report("FINAL ansambl trainval", metrics(yt, pred_ens_f, y_train),
               per_h_acc(yt, pred_ens_f, hs))
    print("  macierz pomylek (wiersz=prawda):\n", m["cm"])
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
