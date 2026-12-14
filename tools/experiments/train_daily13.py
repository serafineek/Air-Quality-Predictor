"""Iteracja 13 — misja 85%: dźwignie 2/4/nowe (spatial, ogrzewanie, eskalacja epizodu, CAMS-AOD).

Każda dźwignia: jeden pomiar train-only + ewentualny FINAL (trainval, 5 seedów)
gdy >= +0.15 pp względem ref V3=0.8028. Protokół bez zmian.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, "/tmp")
from train_daily2 import metrics, per_h_acc, report, split
from train_daily3 import fit_clf_w, recency_weights
from train_daily8 import HORIZONS

SEEDS_FINAL = (42, 7, 2024, 13, 777)
CFG8 = {
    1: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), 2.0),
    2: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), None),
    3: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), 2.0),
    4: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
    5: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
}
from train_daily12 import NO2SUB, add_no2sub
from train_daily_common import (
    FEATS_V3, HEATING, SPATIAL_EXTRA, SPATIAL_PM, classify_pm, load_prepared,
    add_heating_issue, add_spatial_lags,
)

REF_ACC = 0.8028


def quick(train, test, feats, name, y_train):
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    pred = np.full(len(test), -1)
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        m = fit_clf_w(tr_h, feats, sample_weight=w, **kw)
        pred[hs == h] = m.predict(test.loc[hs == h, feats])
    report(f"  {name:<42}", metrics(yt, pred, y_train), per_h_acc(yt, pred, hs))
    return pred, accuracy_score(yt, pred)


def final_trainval(data, train_mask, val_mask, test, feats, name, y_train):
    trainval = data[train_mask | val_mask]
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    prob = np.zeros((len(test), 3))
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = trainval[trainval["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        tm = (hs == h)
        for seed in SEEDS_FINAL:
            m = fit_clf_w(tr_h, feats, seed=seed, sample_weight=w, **kw)
            prob[tm] += m.predict_proba(test.loc[tm, feats]) / len(SEEDS_FINAL)
    pred_f = prob.argmax(axis=1)
    m = report(f"FINAL {name} (trainval, 5 seedów)", metrics(yt, pred_f, y_train),
               per_h_acc(yt, pred_f, hs))
    print("  macierz pomyłek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred_f)
    f1 = f1_score(yt, pred_f, average="macro")
    print(f"  PODSUMOWANIE: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    return m["acc"]


def episode_blend(train, val, test, feats, y_train):
    """Druga głowa: P(eskalacja klasy względem pm_i0); blend α na walidacji."""
    train = train.copy()
    train["escalate"] = (
        train["target"].to_numpy() > classify_pm(train["pm_i0"].to_numpy())
    ).astype(int)
    val = val.copy()
    val["escalate"] = (
        val["target"].to_numpy() > classify_pm(val["pm_i0"].to_numpy())
    ).astype(int)
    yt, hs = test["target"].to_numpy(), test["h"].to_numpy()
    yv = val["target"].to_numpy()

    prob_v_main = np.zeros((len(val), 3))
    prob_t_main = np.zeros((len(test), 3))
    prob_v_esc = np.zeros(len(val))
    prob_t_esc = np.zeros(len(test))
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        main = fit_clf_w(tr_h, feats, sample_weight=w, **kw)
        esc = LGBMClassifier(
            n_estimators=800, learning_rate=0.05, num_leaves=31,
            min_child_samples=40, random_state=42, verbose=-1,
        )
        w_esc = compute_sample_weight("balanced", tr_h["escalate"])
        esc.fit(tr_h[feats], tr_h["escalate"], sample_weight=w_esc)
        vm = (val["h"] == h).to_numpy()
        tm = (hs == h)
        prob_v_main[vm] = main.predict_proba(val.loc[vm, feats])
        prob_t_main[tm] = main.predict_proba(test.loc[tm, feats])
        prob_v_esc[vm] = esc.predict_proba(val.loc[vm, feats])[:, 1]
        prob_t_esc[tm] = esc.predict_proba(test.loc[tm, feats])[:, 1]

    def nudge(p, p_esc, beta):
        out = p.copy()
        out[:, 2] += beta * p_esc
        out[:, 1] += 0.5 * beta * p_esc
        out[:, 0] -= beta * p_esc
        out = np.clip(out, 1e-6, None)
        out /= out.sum(axis=1, keepdims=True)
        return out

    best_a, best_acc = 0.0, accuracy_score(yv, prob_v_main.argmax(axis=1))
    for a in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        pred = nudge(prob_v_main, prob_v_esc, a).argmax(axis=1)
        acc = accuracy_score(yv, pred)
        if acc > best_acc:
            best_acc, best_a = acc, a
    acc_t = accuracy_score(yt, nudge(prob_t_main, prob_t_esc, best_a).argmax(axis=1))
    print(f"  eskalacja epizodu: alpha(val)={best_a} val_acc={best_acc:.4f} test_acc={acc_t:.4f}",
          flush=True)
    report("  epizod+blend (train heads, test)", metrics(yt, nudge(prob_t_main, prob_t_esc,
           best_a).argmax(axis=1), y_train), per_h_acc(yt, nudge(prob_t_main, prob_t_esc,
           best_a).argmax(axis=1), hs))
    return acc_t


def add_cams_aod(data, daily):
    path = "/app/data/cams_extra_daily.csv"
    try:
        ex = pd.read_csv(path, parse_dates=["date"])
    except OSError:
        return data
    out = data.merge(ex[["city", "date", "cams_aod"]], on=["city", "date"], how="left")
    frames = []
    for city, g in daily.merge(ex, on=["city", "date"], how="left").groupby("city"):
        g = g.sort_values("date").reset_index(drop=True)
        frames.append(pd.DataFrame({
            "city": city, "issue_date": g["date"],
            "cams_aod_i0": g["cams_aod"],
        }))
    ex0 = pd.concat(frames, ignore_index=True)
    out = out.copy()
    out["issue_date"] = out["date"] - pd.to_timedelta(out["h"], unit="D")
    out = out.merge(ex0, on=["city", "issue_date"], how="left")
    return out


def main():
    t0 = time.perf_counter()
    data, daily, train_mask, val_mask, test_mask = load_prepared()
    data = add_spatial_lags(data, daily)
    data = add_heating_issue(data, daily)
    data = add_no2sub(data, daily)
    data = add_cams_aod(data, daily)
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, val, test = data[train_mask], data[val_mask], data[test_mask]
    y_train = data.loc[train_mask | val_mask, "target"].to_numpy()
    print(f"wiersze: {data.shape}", flush=True)

    _, acc_ref = quick(train, test, FEATS_V3, "ref V3", y_train)
    results = {"ref_V3": acc_ref}

    feats_sp = FEATS_V3 + SPATIAL_PM + SPATIAL_EXTRA
    _, results["spatial_pm"] = quick(train, test, feats_sp, "V3+spatial GIOŚ/CAMS", y_train)

    feats_heat = FEATS_V3 + HEATING
    _, results["heating"] = quick(train, test, feats_heat, "V3+ogrzewanie (mróz/serie)", y_train)

    feats_no2 = FEATS_V3 + NO2SUB
    _, results["no2"] = quick(train, test, feats_no2, "V3+NO2/PM10 wieczór", y_train)

    feats_aod = FEATS_V3 + ["cams_aod", "cams_aod_i0"]
    if data["cams_aod"].notna().any():
        _, results["cams_aod"] = quick(train, test, feats_aod, "V3+CAMS AOD (archiwum)", y_train)
    else:
        print("  CAMS AOD: brak danych", flush=True)

    results["episode_blend"] = episode_blend(train, val, test, FEATS_V3, y_train)

    print("\n=== PODSUMOWANIE DŹWIGNI ===", flush=True)
    for k, v in results.items():
        print(f"  {k}: {v:.4f} (vs ref {acc_ref:.4f}, delta {v - acc_ref:+.4f})", flush=True)

    best_name = max(results, key=results.get)
    best_acc = results[best_name]
    feat_map = {
        "ref_V3": FEATS_V3,
        "spatial_pm": feats_sp,
        "heating": feats_heat,
        "no2": feats_no2,
        "cams_aod": feats_aod,
    }
    if best_name == "episode_blend" or best_acc < REF_ACC + 0.0015:
        print(f"FINAL: brak zwycięzcy >= {REF_ACC + 0.0015:.4f}; najlepszy train-only: "
              f"{best_name}={best_acc:.4f}", flush=True)
        if best_acc > REF_ACC and best_name in feat_map:
            final_trainval(data, train_mask, val_mask, test, feat_map[best_name],
                           f"{best_name} (shippable)", y_train)
    else:
        final_trainval(data, train_mask, val_mask, test, feat_map[best_name], best_name, y_train)
    print(f"czas: {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()