"""Wybór zwycięzcy WYŁĄCZNIE na walidacji (Q4-2023); jeden pomiar na teście 2024.

Dźwignie: V3 (ref), +NO2, +spatial_pm, +heating, +CAMS-AOD, kalibracja izotoniczna,
wagi decyzyjne, blend eskalacji epizodu (α z val). Test 2024 raportowany raz na końcu.
"""
import sys
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, "/tmp")
from train_daily2 import metrics, per_h_acc, report, split
from train_daily3 import fit_clf_w, recency_weights
from train_daily8 import HORIZONS
from train_daily12 import NO2SUB, add_no2sub
from train_daily_common import (
    FEATS_V3, HEATING, SPATIAL_EXTRA, SPATIAL_PM, classify_pm, load_prepared,
    add_heating_issue, add_spatial_lags,
)

SEEDS = (42, 7, 2024, 13, 777)
CFG8 = {
    1: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), 2.0),
    2: (dict(num_leaves=47, learning_rate=0.035, n_estimators=1400, min_child_samples=40), None),
    3: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), 2.0),
    4: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
    5: (dict(num_leaves=31, learning_rate=0.05, n_estimators=1200, min_child_samples=30), None),
}
GRID_W = (0.8, 0.9, 1.0, 1.1, 1.25)
BASELINE_V8 = 0.7917


def fit_probs(train, X, feats):
    rows = []
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        for seed in SEEDS:
            m = fit_clf_w(tr_h, feats, seed=seed, sample_weight=w, **kw)
            p = m.predict_proba(X.loc[X["h"] == h, feats])
            rows.append((h, p))
    return rows


def probs_for_split(train, split_df, feats):
    """Prawdopodobieństwa per horyzont (uśrednione po seedach)."""
    out = np.zeros((len(split_df), 3))
    for h in HORIZONS:
        kw, hl = CFG8[h]
        tr_h = train[train["h"] == h]
        w = recency_weights(tr_h["date"], hl) if hl else None
        mask = split_df["h"].to_numpy() == h
        if not mask.any():
            continue
        p = np.zeros((mask.sum(), 3))
        for seed in SEEDS:
            m = fit_clf_w(tr_h, feats, seed=seed, sample_weight=w, **kw)
            p += m.predict_proba(split_df.loc[mask, feats]) / len(SEEDS)
        out[mask] = p
    return out


def acc_from_probs(y, prob):
    return accuracy_score(y, prob.argmax(axis=1))


def add_cams_aod(data, daily):
    try:
        ex = pd.read_csv("/app/data/cams_extra_daily.csv", parse_dates=["date"])
    except OSError:
        return data, []
    out = data.merge(ex[["city", "date", "cams_aod"]], on=["city", "date"], how="left")
    frames = []
    for city, g in daily.merge(ex, on=["city", "date"], how="left").groupby("city"):
        g = g.sort_values("date").reset_index(drop=True)
        frames.append(pd.DataFrame({
            "city": city, "issue_date": g["date"], "cams_aod_i0": g["cams_aod"],
        }))
    ex0 = pd.concat(frames, ignore_index=True)
    out = out.copy()
    out["issue_date"] = out["date"] - pd.to_timedelta(out["h"], unit="D")
    out = out.merge(ex0, on=["city", "issue_date"], how="left")
    return out, ["cams_aod", "cams_aod_i0"]


def episode_nudge(prob, p_esc, beta):
    out = prob.copy()
    out[:, 2] += beta * p_esc
    out[:, 1] += 0.5 * beta * p_esc
    out[:, 0] -= beta * p_esc
    out = np.clip(out, 1e-6, None)
    out /= out.sum(axis=1, keepdims=True)
    return out


def esc_probs(train, split_df, feats):
    train = train.copy()
    train["escalate"] = (
        train["target"].to_numpy() > classify_pm(train["pm_i0"].to_numpy())
    ).astype(int)
    out = np.zeros(len(split_df))
    for h in HORIZONS:
        tr_h = train[train["h"] == h]
        esc = LGBMClassifier(
            n_estimators=800, learning_rate=0.05, num_leaves=31,
            min_child_samples=40, random_state=42, verbose=-1,
        )
        w_esc = compute_sample_weight("balanced", tr_h["escalate"])
        esc.fit(tr_h[feats], tr_h["escalate"], sample_weight=w_esc)
        mask = split_df["h"].to_numpy() == h
        out[mask] = esc.predict_proba(split_df.loc[mask, feats])[:, 1]
    return out


def main():
    t0 = time.perf_counter()
    data, daily, train_mask, val_mask, test_mask = load_prepared()
    data = add_spatial_lags(data, daily)
    data = add_heating_issue(data, daily)
    data = add_no2sub(data, daily)
    data, aod_cols = add_cams_aod(data, daily)
    data = data.reset_index(drop=True)
    train_mask, val_mask, test_mask = split(data)
    train, val, test = data[train_mask], data[val_mask], data[test_mask]
    yv = val["target"].to_numpy()
    y_trainval = data.loc[train_mask | val_mask, "target"].to_numpy()

    candidates = {
        "V3": FEATS_V3,
        "V3_NO2": FEATS_V3 + NO2SUB,
        "V3_spatial": FEATS_V3 + SPATIAL_PM + SPATIAL_EXTRA,
        "V3_heating": FEATS_V3 + HEATING,
    }
    if aod_cols:
        candidates["V3_aod"] = FEATS_V3 + aod_cols

    val_scores = {}
    val_probs = {}
    print("=== WALIDACJA Q4-2023 (wybór zwycięzcy) ===", flush=True)
    for name, feats in candidates.items():
        pv = probs_for_split(train, val, feats)
        acc = acc_from_probs(yv, pv)
        val_scores[name] = acc
        val_probs[name] = pv
        print(f"  {name}: val acc={acc:.4f}", flush=True)

    best = max(val_scores, key=val_scores.get)
    best_feats = candidates[best]
    pv_best = val_probs[best]
    print(f"  wybrany zestaw cech: {best} (val={val_scores[best]:.4f})", flush=True)

    # post-hoc tylko na val, aplikowane do zwycięzcy
    post = {"argmax": (0.0, pv_best)}
    # izotoniczna per (h, klasa)
    pv_iso = pv_best.copy()
    hv = val["h"].to_numpy()
    for h in HORIZONS:
        for k in range(3):
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            iso.fit(pv_best[hv == h, k], (yv[hv == h] == k).astype(float))
            pv_iso[hv == h, k] = iso.predict(pv_best[hv == h, k])
    post["isotonic"] = (0.0, pv_iso)
    print(f"  isotonic val={acc_from_probs(yv, pv_iso):.4f}", flush=True)

    # wagi decyzyjne per h
    pv_w = pv_best.copy()
    for h in HORIZONS:
        best_acc, best_w = -1, (1.0, 1.0, 1.0)
        for w0 in GRID_W:
            for w1 in GRID_W:
                for w2 in GRID_W:
                    p = pv_best[hv == h] * np.array([w0, w1, w2])
                    acc = accuracy_score(yv[hv == h], p.argmax(axis=1))
                    if acc > best_acc:
                        best_acc, best_w = acc, (w0, w1, w2)
        pv_w[hv == h] = pv_best[hv == h] * np.array(best_w)
        print(f"  h={h} wagi={best_w} val_acc={best_acc:.4f}", flush=True)
    post["weights"] = (0.0, pv_w)
    print(f"  weights pooled val={acc_from_probs(yv, pv_w):.4f}", flush=True)

    p_esc_v = esc_probs(train, val, best_feats)
    best_beta, best_acc = 0.0, acc_from_probs(yv, pv_best)
    for beta in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        acc = acc_from_probs(yv, episode_nudge(pv_best, p_esc_v, beta))
        if acc > best_acc:
            best_acc, best_beta = acc, beta
    post["episode"] = (best_beta, episode_nudge(pv_best, p_esc_v, best_beta))
    print(f"  episode beta={best_beta} val={best_acc:.4f}", flush=True)

    post_name = max(post, key=lambda k: acc_from_probs(yv, post[k][1]))
    post_param = post[post_name]
    if acc_from_probs(yv, post_param[1]) <= val_scores[best] + 0.0005:
        post_name = "argmax"
    print(f"  wybrany post-hoc: {post_name}", flush=True)

    # --- JEDEN pomiar test 2024 ---
    trainval = data[train_mask | val_mask]
    pt = probs_for_split(trainval, test, best_feats)
    yt = test["target"].to_numpy()
    hs = test["h"].to_numpy()
    if post_name == "isotonic":
        for h in HORIZONS:
            for k in range(3):
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
                iso.fit(val_probs[best][hv == h, k], (yv[hv == h] == k).astype(float))
                pt[hs == h, k] = iso.predict(pt[hs == h, k])
        pred = pt.argmax(axis=1)
    elif post_name == "weights":
        for h in HORIZONS:
            best_acc, best_w = -1, (1.0, 1.0, 1.0)
            pv_h = val_probs[best][hv == h]
            for w0 in GRID_W:
                for w1 in GRID_W:
                    for w2 in GRID_W:
                        p = pv_h * np.array([w0, w1, w2])
                        acc = accuracy_score(yv[hv == h], p.argmax(axis=1))
                        if acc > best_acc:
                            best_acc, best_w = acc, (w0, w1, w2)
            pt[hs == h] = pt[hs == h] * np.array(best_w)
        pred = pt.argmax(axis=1)
    elif post_name == "episode":
        beta = post_param[0]
        p_esc_t = esc_probs(trainval, test, best_feats)
        pred = episode_nudge(pt, p_esc_t, beta).argmax(axis=1)
    else:
        pred = pt.argmax(axis=1)

    m = report(
        f"TEST 2024 FINAL ({best}+{post_name}, trainval+5seed)",
        metrics(yt, pred, y_trainval),
        per_h_acc(yt, pred, hs),
    )
    print("  macierz pomyłek (wiersz=prawda):\n", m["cm"])
    bal = balanced_accuracy_score(yt, pred)
    f1 = f1_score(yt, pred, average="macro")
    print(f"  PODSUMOWANIE TEST: acc={m['acc']:.4f} bal={bal:.4f} f1={f1:.4f}")
    print(f"  vs live v8={BASELINE_V8:.4f} delta={m['acc']-BASELINE_V8:+.4f}")
    print(f"WINNER_FEATURES={best}")
    print(f"WINNER_POST={post_name}")
    print(f"FEAT_LIST_LEN={len(best_feats)}")
    print(f"czas: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()