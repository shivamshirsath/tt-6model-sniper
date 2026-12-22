"""
V23.2 Fast Verification Gate (Uses existing data/v23_bo5_cache.parquet — NO 11-min rebuild).
Adds 18 Market-Specific Online Latent Ratings targeting +1.5 Sets, +2.5 Sets, and Over 3.5 Sets:
  - Online Over-3.5 Propensity Rating (theta_H + theta_A - gap)
  - Online +2.5 Sweep-Defense vs Sweep-Attack Rating (res1_H - swp_A)
  - Online +1.5 Competitiveness vs Dominance Rating (res2_H - dom_A)
  - Opponent-Adjusted Sweep-Resistance Residuals & Analytical Overdispersed Bo5

Run from D:\tt_engine>:
    python verify_v23_v2.py
"""
from __future__ import annotations

import math
import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from features_tt_v22 import TT_FEATURES_V22
from features_tt_v23 import TT_FEATURES_V23

warnings.filterwarnings("ignore")

CACHE_PARQUET = os.path.join("data", "v23_bo5_cache.parquet")
CACHE_V23_2 = os.path.join("data", "v23_2_bo5_cache.parquet")
CANONICAL_TARGETS = ["ML", "+1.5 Sets", "+2.5 Sets", "Over 3.5 Sets"]

V23_2_ADDON = [
    # Over 3.5 Latent Propensity Engine (5)
    "ov35_prop_prob", "ov35_theta_sum", "h_ov35_theta", "a_ov35_theta", "ov35_theta_diff",
    # +2.5 Sweep-Defense vs Sweep-Attack Engine (6)
    "p25_lat_prob_h", "p25_lat_prob_a", "h_res1_lat", "a_res1_lat", "h_swp_lat", "a_swp_lat",
    # +1.5 Competitiveness vs Dominance Engine (6)
    "p15_lat_prob_h", "p15_lat_prob_a", "h_res2_lat", "a_res2_lat", "h_dom_lat", "a_dom_lat",
    # Overdispersed Bo5 Analytical Over 3.5 (1)
    "ov35_beta_binom",
]


def _sig(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(x, 20.0)))
    z = math.exp(max(x, -20.0))
    return z / (1.0 + z)


def build_market_latent_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Fast O(N) timestamp-batched zero-leakage market-specific latent rating builder (~25s for 728k rows)."""
    n = len(df)
    ts_arr = df["Timestamp"].values.astype(np.int64)
    lg_arr = df["League"].values
    h_arr = df["HomeTeam"].values
    a_arr = df["AwayTeam"].values
    hs_arr = df["HomeSets"].values.astype(np.int32)
    as_arr = df["AwaySets"].values.astype(np.int32)
    # Use pre-match V23 skill gap & set volatility
    gap_arr = df["melo_r_diff"].values.astype(np.float64)
    pmean_arr = df["rating_prob_mean"].values.astype(np.float64)
    svol_arr = df["set_vol_sum"].values.astype(np.float64)

    out = np.zeros((n, len(V23_2_ADDON)), dtype=np.float32)

    # Latent states
    lg_ov_bias = {}
    ov_theta = {}      # Player match-length propensity
    res1_lat = {}      # Player +2.5 defense (avoid getting swept 0-3)
    swp_lat = {}       # Player 3-0 sweep attack
    res2_lat = {}      # Player +1.5 defense (win >= 2 sets)
    dom_lat = {}       # Player -1.5 dominance (win 3-0 or 3-1)

    i = 0
    while i < n:
        ts = int(ts_arr[i])
        j = i + 1
        while j < n and ts_arr[j] == ts:
            j += 1

        batch_pre = []
        for k in range(i, j):
            h, a, lg = h_arr[k], a_arr[k], lg_arr[k]
            gap = gap_arr[k]
            agap = abs(gap)

            # 1. Over 3.5 Propensity
            lb = lg_ov_bias.get(lg, 0.95)
            ht, at = ov_theta.get(h, 0.0), ov_theta.get(a, 0.0)
            p_ov = _sig(lb + ht + at - 0.55 * agap)

            # 2. +2.5 Sweep Defense vs Attack
            hr1, ar1 = res1_lat.get(h, 0.0), res1_lat.get(a, 0.0)
            hsw, asw = swp_lat.get(h, 0.0), swp_lat.get(a, 0.0)
            p_h25 = _sig(1.65 + hr1 - asw + 0.70 * gap)
            p_a25 = _sig(1.65 + ar1 - hsw - 0.70 * gap)

            # 3. +1.5 Competitiveness vs Dominance
            hr2, ar2 = res2_lat.get(h, 0.0), res2_lat.get(a, 0.0)
            hdm, adm = dom_lat.get(h, 0.0), dom_lat.get(a, 0.0)
            p_h15 = _sig(0.65 + hr2 - adm + 1.05 * gap)
            p_a15 = _sig(0.65 + ar2 - hdm - 1.05 * gap)

            # 4. Overdispersed Beta-Binomial Bo5 Over 3.5 (accounts for within-match tilt/momentum)
            pm = max(0.05, min(0.95, pmean_arr[k]))
            # Higher svol_arr -> higher set-to-set correlation rho -> more 3-0s -> lower Over 3.5
            rho = max(0.0, min(0.35, 0.35 * (svol_arr[k] - 0.45)))
            p3_sweep = (pm ** 3) + rho * pm * (1.0 - pm) * (1.0 + pm)
            q3_sweep = ((1.0 - pm) ** 3) + rho * pm * (1.0 - pm) * (2.0 - pm)
            p_ov_bb = max(0.02, min(0.98, 1.0 - p3_sweep - q3_sweep))

            out[k] = (
                p_ov, ht + at, ht, at, ht - at,
                p_h25, p_a25, hr1, ar1, hsw, asw,
                p_h15, p_a15, hr2, ar2, hdm, adm,
                p_ov_bb,
            )
            batch_pre.append((lb, ht, at, p_ov, hr1, ar1, hsw, asw, p_h25, p_a25, hr2, ar2, hdm, adm, p_h15, p_a15))

        # Batch Update
        for b_idx, k in enumerate(range(i, j)):
            h, a, lg = h_arr[k], a_arr[k], lg_arr[k]
            hs, as_ = int(hs_arr[k]), int(as_arr[k])
            y_ov = 1.0 if (hs + as_) >= 4 else 0.0
            y_h25 = 1.0 if hs >= 1 else 0.0
            y_a25 = 1.0 if as_ >= 1 else 0.0
            y_h15 = 1.0 if hs >= 2 else 0.0
            y_a15 = 1.0 if as_ >= 2 else 0.0

            (lb, ht, at, p_ov, hr1, ar1, hsw, asw, p_h25, p_a25, hr2, ar2, hdm, adm, p_h15, p_a15) = batch_pre[b_idx]

            # SGD updates with mild L2 decay
            err_ov = y_ov - p_ov
            lg_ov_bias[lg] = max(-0.5, min(2.5, lb + 0.015 * err_ov))
            ov_theta[h] = max(-2.5, min(2.5, ht * 0.996 + 0.065 * err_ov))
            ov_theta[a] = max(-2.5, min(2.5, at * 0.996 + 0.065 * err_ov))

            err_h25 = y_h25 - p_h25
            err_a25 = y_a25 - p_a25
            res1_lat[h] = max(-2.5, min(2.5, hr1 * 0.996 + 0.075 * err_h25))
            swp_lat[a] = max(-2.5, min(2.5, asw * 0.996 - 0.075 * err_h25))
            res1_lat[a] = max(-2.5, min(2.5, ar1 * 0.996 + 0.075 * err_a25))
            swp_lat[h] = max(-2.5, min(2.5, hsw * 0.996 - 0.075 * err_a25))

            err_h15 = y_h15 - p_h15
            err_a15 = y_a15 - p_a15
            res2_lat[h] = max(-2.5, min(2.5, hr2 * 0.996 + 0.070 * err_h15))
            dom_lat[a] = max(-2.5, min(2.5, adm * 0.996 - 0.070 * err_h15))
            res2_lat[a] = max(-2.5, min(2.5, ar2 * 0.996 + 0.070 * err_a15))
            dom_lat[h] = max(-2.5, min(2.5, hdm * 0.996 - 0.070 * err_a15))

        i = j

    return pd.DataFrame(out, columns=V23_2_ADDON)


def paired_bootstrap_delta(y_true: np.ndarray, p_old: np.ndarray, p_new: np.ndarray, n_boot: int = 1000, seed: int = 42):
    p_old = np.clip(p_old, 1e-6, 1.0 - 1e-6)
    p_new = np.clip(p_new, 1e-6, 1.0 - 1e-6)
    diff = (-(y_true * np.log(p_old) + (1.0 - y_true) * np.log(1.0 - p_old))) - (
        -(y_true * np.log(p_new) + (1.0 - y_true) * np.log(1.0 - p_new))
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float((means <= 0.0).mean())


def main():
    t0 = time.time()
    print("=" * 100)
    print("V23.2 FAST VERIFICATION GATE (Market-Specific Latent Ratings + Scoreline Blend)")
    print("=" * 100)

    if os.path.exists(CACHE_V23_2):
        df = pd.read_parquet(CACHE_V23_2)
        print(f"Loaded {len(df):,} cached V23.2 Bo5 rows.")
    else:
        df = pd.read_parquet(CACHE_PARQUET)
        t_lat = time.time()
        print(f"Building 18 Market-Specific Latent Ratings on {len(df):,} cached Bo5 rows...")
        lat_df = build_market_latent_ratings(df)
        df = pd.concat([df.reset_index(drop=True), lat_df.reset_index(drop=True)], axis=1)
        df.to_parquet(CACHE_V23_2, index=False)
        print(f"Built & cached V23.2 features in {time.time() - t_lat:.1f}s.")

    ts = np.sort(df["Timestamp"].unique())
    t1, t2, t3 = ts[int(len(ts) * 0.60)], ts[int(len(ts) * 0.70)], ts[int(len(ts) * 0.85)]
    i_fit = np.where(df["Timestamp"] < t1)[0]
    i_es = np.where((df["Timestamp"] >= t1) & (df["Timestamp"] < t2))[0]
    i_te = np.where(df["Timestamp"] >= t3)[0]

    hs, as_ = df["HomeSets"].values.astype(int), df["AwaySets"].values.astype(int)
    y_all = np.column_stack([
        (hs > as_).astype(int),
        ((hs - as_) >= -1).astype(int),
        ((hs - as_) >= -2).astype(int),
        ((hs + as_) >= 4).astype(int),
    ])

    fit_df = df.iloc[i_fit]
    lg_vocab = {lg: idx + 1 for idx, lg in enumerate(fit_df["League"].value_counts()[lambda s: s >= 100].index)}
    grp_vocab = {g: idx + 1 for idx, g in enumerate(fit_df["LeagueGroup"].value_counts()[lambda s: s >= 100].index)}
    lg_all = df["League"].map(lg_vocab).fillna(0).astype(np.int32).values
    grp_all = df["LeagueGroup"].map(grp_vocab).fillna(0).astype(np.int32).values

    cols_v23_2 = TT_FEATURES_V23 + V23_2_ADDON

    def make_frame(idx, cols):
        f = df.iloc[idx][cols].copy()
        f["league_id"] = lg_all[idx]
        f["group_id"] = grp_all[idx]
        return f

    X22_fit, X22_es, X22_te = make_frame(i_fit, TT_FEATURES_V22), make_frame(i_es, TT_FEATURES_V22), make_frame(i_te, TT_FEATURES_V22)
    X23_fit, X23_es, X23_te = make_frame(i_fit, cols_v23_2), make_frame(i_es, cols_v23_2), make_frame(i_te, cols_v23_2)

    print("\n[A/B TEST] V22 (301 cols) vs V23.2 (347 cols) on Strictly Unseen Bo5 Test Set...")
    print(f"{'Market':15s} | {'V22 LL':8s} | {'V23.2 LL':8s} | {'Delta':9s} | {'95% Boot CI':19s} | {'p-val':6s} | {'Status'}")
    print("-" * 92)

    wins = 0
    for m_i, m_name in enumerate(CANONICAL_TARGETS):
        yf, ye, yt = y_all[i_fit, m_i], y_all[i_es, m_i], y_all[i_te, m_i]
        params = dict(
            n_estimators=550, learning_rate=0.045, num_leaves=47, subsample=0.8,
            colsample_bytree=0.45, min_child_samples=120, reg_lambda=25.0,
            random_state=2033 + m_i, verbose=-1, n_jobs=-1,
        )
        m22 = lgb.LGBMClassifier(**params).fit(
            X22_fit, yf, eval_set=[(X22_es, ye)], categorical_feature=["league_id", "group_id"],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        m23 = lgb.LGBMClassifier(**params).fit(
            X23_fit, yf, eval_set=[(X23_es, ye)], categorical_feature=["league_id", "group_id"],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        p22 = m22.predict_proba(X22_te)[:, 1]
        p23 = m23.predict_proba(X23_te)[:, 1]

        ll22, ll23 = log_loss(yt, p22), log_loss(yt, p23)
        delta, lo, hi, pval = paired_bootstrap_delta(yt, p22, p23)
        passed = (delta > 0) and (pval < 0.05)
        if passed:
            wins += 1
        print(f"{m_name:15s} | {ll22:8.5f} | {ll23:8.5f} | {-delta:+9.5f} | [{lo:+.5f}, {hi:+.5f}] | {pval:6.3f} | {'PASS' if passed else 'WEAK'}")

    print("=" * 100)
    print(f"Finished in {(time.time() - t0)/60.0:.1f} min | Significant Wins: {wins}/4")
    if wins >= 3:
        print("VERDICT: GREEN LIGHT — V23.2 beats V22 across markets! Ready for full train_v23_tt.py.")
    else:
        print("VERDICT: Share the table above — we will inspect top feature importances & tune.")
    print("=" * 100)


if __name__ == "__main__":
    main()