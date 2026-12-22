"""
V22 Apex Selective-Sniper Table-Tennis Feature Engine (301 Numeric + 2 Categorical Features).

Paradigm Shift Over V21:
- Kalman Filter Skill & Skill-Velocity Tracker (latent skill + momentum velocity + variance)
- Point-Closeness / PPS-Adjusted Elo (separates dominant 3:0s from lucky deuce 3:0s)
- Archetype Clash Features (Grit Index vs Sweep Threat, Collapse Risk, Asymmetric Clash)
- Fatigue-Adjusted Skill & Schedule-Adjusted (SOS) Recent Win Rate
- Elo-vs-Form Divergence (regime-shift / trap detector signal)
- Exact O(N) timestamp-batched zero-leakage updates & verified Home <-> Away mirroring
"""
from __future__ import annotations

import math
import os
import re
import unicodedata
from collections import deque
from typing import Any

import numpy as np
import pandas as pd

DATA_PATH = os.path.join("data", "master_tt_data.csv")
BANNED_PATH = os.path.join("data", "v17_banned_leagues.txt")

SCORELINE_CLASSES = [(3, 0), (3, 1), (3, 2), (2, 3), (1, 3), (0, 3)]
SCORELINE_TO_IDX = {sc: i for i, sc in enumerate(SCORELINE_CLASSES)}

# 1. Symmetric features (42) — unchanged under Home <-> Away swap
SYM_FEATURES = [
    "league_log_matches", "league_avg_pps", "league_avg_elo_gap",
    "lg_over35_rate", "lg_sweep_rate",
    "rd_sum", "vol_sum", "ts_sigma_joint",
    "abs_elo_slow_diff", "abs_mov_diff", "abs_ts_mu_diff",
    "min_resist1", "min_resist2", "max_sweep_threat",
    "min_rec_res1_5", "min_rec_res2_5",
    "h2h_log_meetings", "h2h_days_since", "h2h_over35_rate", "h2h_avg_sets",
    "is_rematch_today", "exp_pps", "hour_sin", "hour_cos", "ana_over35",
    "min_lg_log_games", "max_24h_sets",
    "g2_vol_sum", "abs_set_elo_diff", "h2h_abs_streak", "min_tod_games",
    "common_opp_cnt", "max_zero_set_r20", "max_ss_std10", "abs_bt_diff",
    # V22 additions (7)
    "kalman_var_sum", "abs_kalman_diff", "abs_kalman_vel_diff",
    "abs_pt_elo_diff", "min_grit_idx", "max_collapse_risk", "max_clash_sweep_risk",
]

# 2. Paired Home/Away features (90 pairs = 180) — swapped under Home <-> Away swap
PAIR_FEATURES = [
    ("h_elo_slow", "a_elo_slow"),
    ("h_elo_fast", "a_elo_fast"),
    ("h_elo_mom", "a_elo_mom"),
    ("h_mov_elo", "a_mov_elo"),
    ("h_lg_elo", "a_lg_elo"),
    ("h_rd", "a_rd"),
    ("h_log_games", "a_log_games"),
    ("h_ts_mu", "a_ts_mu"),
    ("h_ts_sigma", "a_ts_sigma"),
    ("h_ts_cons", "a_ts_cons"),
    ("h_ema_wr", "a_ema_wr"),
    ("h_ema_ss", "a_ema_ss"),
    ("h_w3", "a_w3"),
    ("h_w10", "a_w10"),
    ("h_w20", "a_w20"),
    ("h_form_accel", "a_form_accel"),
    ("h_nsd10", "a_nsd10"),
    ("h_vol10", "a_vol10"),
    ("h_opp10", "a_opp10"),
    ("h_res10", "a_res10"),
    ("h_sweep10", "a_sweep10"),
    ("h_decider10", "a_decider10"),
    ("h_clutch10", "a_clutch10"),
    ("h_sov", "a_sov"),
    ("h_sol", "a_sol"),
    ("h_p30", "a_p30"),
    ("h_p31", "a_p31"),
    ("h_p32", "a_p32"),
    ("h_p23", "a_p23"),
    ("h_p13", "a_p13"),
    ("h_p03", "a_p03"),
    ("h_resist1", "a_resist1"),
    ("h_resist2", "a_resist2"),
    ("h_rec_res1_5", "a_rec_res1_5"),
    ("h_rec_res2_5", "a_rec_res2_5"),
    ("ana_h_p15", "ana_a_p15"),
    ("ana_h_p25", "ana_a_p25"),
    ("h2h_h_res1", "h2h_a_res1"),
    ("h2h_h_res2", "h2h_a_res2"),
    ("h_sess_games", "a_sess_games"),
    ("h_sess_sets", "a_sess_sets"),
    ("h_sess_ss", "a_sess_ss"),
    ("h_sess_elo_chg", "a_sess_elo_chg"),
    ("h_sess_lstreak", "a_sess_lstreak"),
    ("h_tilt", "a_tilt"),
    ("h_mins_rest", "a_mins_rest"),
    ("h_is_b2b", "a_is_b2b"),
    ("h_7d_games", "a_7d_games"),
    ("h_pps10", "a_pps10"),
    ("h_lg_log_games", "a_lg_log_games"),
    ("h_fav_wr", "a_fav_wr"),
    ("h_fav_sweep", "a_fav_sweep"),
    ("h_dog_res1", "a_dog_res1"),
    ("h_dog_res2", "a_dog_res2"),
    ("h_sess_wr", "a_sess_wr"),
    ("h_sess_wstreak", "a_sess_wstreak"),
    ("h_24h_games", "a_24h_games"),
    ("h_24h_sets", "a_24h_sets"),
    ("h_w5", "a_w5"),
    ("h_set_elo", "a_set_elo"),
    ("h_g2_vol", "a_g2_vol"),
    ("h_vs_str_wr", "a_vs_str_wr"),
    ("h_vs_str_r1", "a_vs_str_r1"),
    ("h_vs_str_r2", "a_vs_str_r2"),
    ("h_vs_wk_wr", "a_vs_wk_wr"),
    ("h_vs_wk_sw", "a_vs_wk_sw"),
    ("h_res5", "a_res5"),
    ("h_res20", "a_res20"),
    ("h_sess_opp_elo", "a_sess_opp_elo"),
    ("h_tod_wr", "a_tod_wr"),
    ("h_elo_peak_gap", "a_elo_peak_gap"),
    ("h_bt_str", "a_bt_str"),
    ("h_zero_set_r20", "a_zero_set_r20"),
    ("h_ss_std10", "a_ss_std10"),
    ("h_fav_shock_r", "a_fav_shock_r"),
    ("h_common_opp_ss", "a_common_opp_ss"),
    ("h_wstreak_all", "a_wstreak_all"),
    ("h_lstreak_all", "a_lstreak_all"),
    ("h_sess_fatigue_idx", "a_sess_fatigue_idx"),
    # V22 additions (11 pairs)
    ("h_kalman_mu", "a_kalman_mu"),
    ("h_kalman_var", "a_kalman_var"),
    ("h_kalman_vel", "a_kalman_vel"),
    ("h_pt_elo", "a_pt_elo"),
    ("h_closeness10", "a_closeness10"),
    ("h_grit_idx", "a_grit_idx"),
    ("h_collapse_risk", "a_collapse_risk"),
    ("h_clash_swept", "a_clash_swept"),
    ("h_elo_form_div", "a_elo_form_div"),
    ("h_fat_adj_elo", "a_fat_adj_elo"),
    ("h_sos_adj_wr", "a_sos_adj_wr"),
]

# 3. Anti-symmetric signed features (65) — negated under Home <-> Away swap
NEG_FEATURES = [
    "elo_slow_diff", "elo_glicko_z", "elo_fast_diff", "elo_mom_diff",
    "mov_elo_diff", "mov_glicko_z", "lg_elo_diff", "global_vs_lg_gap",
    "rd_diff", "ts_mu_diff", "ts_cons_diff", "ts_z_score",
    "ema_wr_diff", "ema_ss_diff", "w3_diff", "w10_diff", "w20_diff", "nsd10_diff",
    "opp10_diff", "res10_diff", "sweep10_diff", "sov_diff", "sol_diff",
    "resist1_diff", "resist2_diff",
    "sess_games_diff", "sess_sets_diff", "sess_ss_diff",
    "mins_rest_diff", "games_7d_diff",
    "h2h_elo_surprise", "rematch_last_won", "rematch_last_nsd",
    "lg_log_games_diff", "fav_wr_diff", "dog_res1_diff", "dog_res2_diff",
    "sess_wr_diff", "sess_wstreak_diff", "w5_diff",
    "set_elo_diff", "g2_vol_diff", "vs_str_wr_diff", "vs_str_r1_diff", "vs_str_r2_diff",
    "vs_wk_wr_diff", "res5_diff", "res20_diff", "tod_wr_diff",
    "h2h_style_edge", "h2h_streak",
    "bt_str_diff", "zero_set_r20_diff", "ss_std10_diff",
    "common_opp_edge", "global_streak_diff",
    # V22 additions (9)
    "kalman_mu_diff", "kalman_z", "kalman_vel_diff",
    "pt_elo_diff", "grit_diff", "collapse_risk_diff",
    "clash_swept_diff", "fat_adj_elo_diff", "sos_adj_wr_diff",
]

# 4. Complement probability features (14) — mapped to 1 - p under Home <-> Away swap
COMP_FEATURES = [
    "elo_slow_prob", "mov_set_prob", "lg_elo_prob", "ts_win_prob",
    "h2h_wr", "h2h_ss", "h2h_decayed_wr", "h2h_decayed_ss",
    "h2h_last5_wr", "h2h_last5_ss", "set_elo_prob", "bt_win_prob",
    # V22 additions (2)
    "kalman_win_prob", "pt_elo_prob",
]

TT_FEATURES_V22 = (
    SYM_FEATURES
    + [col for pair in PAIR_FEATURES for col in pair]
    + NEG_FEATURES
    + COMP_FEATURES
)
CATEGORICAL_FEATURES = ["League", "LeagueGroup"]

_COL_TO_IDX = {c: i for i, c in enumerate(TT_FEATURES_V22)}
_PAIR_H_IDX = np.array([_COL_TO_IDX[h] for h, _ in PAIR_FEATURES], dtype=np.int64)
_PAIR_A_IDX = np.array([_COL_TO_IDX[a] for _, a in PAIR_FEATURES], dtype=np.int64)
_NEG_IDX = np.array([_COL_TO_IDX[c] for c in NEG_FEATURES], dtype=np.int64)
_COMP_IDX = np.array([_COL_TO_IDX[c] for c in COMP_FEATURES], dtype=np.int64)

assert len(TT_FEATURES_V22) == 301


def mirror_features_v22(X_num: np.ndarray) -> np.ndarray:
    """Exact O(N) Home <-> Away symmetry mirror for 2x training & Test-Time Augmentation."""
    Xm = X_num.copy()
    h_vals = X_num[:, _PAIR_H_IDX].copy()
    a_vals = X_num[:, _PAIR_A_IDX].copy()
    Xm[:, _PAIR_H_IDX] = a_vals
    Xm[:, _PAIR_A_IDX] = h_vals
    Xm[:, _NEG_IDX] = -X_num[:, _NEG_IDX]
    Xm[:, _COMP_IDX] = 1.0 - X_num[:, _COMP_IDX]
    return Xm


_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)


def _norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def _trueskill_v_w(t: float) -> tuple[float, float]:
    cdf = _norm_cdf(t)
    if cdf < 1e-9:
        return -t, 1.0
    v = _norm_pdf(t) / cdf
    w = v * (v + t)
    return v, max(0.0, min(1.0, w))


def _fast_std(seq) -> float:
    n = len(seq)
    if n < 2:
        return 0.35
    mean = sum(seq) / n
    return math.sqrt(sum((x - mean) * (x - mean) for x in seq) / n)


def norm_name(value: Any) -> str:
    s = unicodedata.normalize("NFKC", str(value or "")).strip().lower()
    return re.sub(r"\s+", " ", s)


def norm_league(value: Any) -> str:
    s = unicodedata.normalize("NFKC", str(value or "UNKNOWN")).strip()
    s = re.sub(r"\s+", " ", s)
    return s if s else "UNKNOWN"


def league_group(value: str) -> str:
    return value.split(".", 1)[0].strip() if "." in value else value


def load_banned_leagues(path: str = BANNED_PATH) -> set[str]:
    if not os.path.exists(path):
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return {norm_league(x) for x in f if x.strip() and not x.lstrip().startswith("#")}


def load_tt_dataset(path: str = DATA_PATH, banned_leagues: set[str] | None = None) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot find {path}. Put master_tt_data.csv in data/.")
    df = pd.read_csv(path, low_memory=False)
    aliases = {
        "matchid": "MatchID", "match_id": "MatchID", "id": "MatchID",
        "timestamp": "Timestamp", "unix_timestamp": "Timestamp",
        "date": "Date", "datetime": "Date",
        "league": "League", "competition": "League",
        "bestof": "BestOf", "best_of": "BestOf",
        "hometeam": "HomeTeam", "home_team": "HomeTeam",
        "awayteam": "AwayTeam", "away_team": "AwayTeam",
        "homesets": "HomeSets", "home_sets": "HomeSets",
        "awaysets": "AwaySets", "away_sets": "AwaySets",
        "totalpts": "TotalPts", "total_points": "TotalPts",
    }
    rename = {c: aliases[str(c).strip().lower().replace(" ", "")]
              for c in df.columns if str(c).strip().lower().replace(" ", "") in aliases}
    df = df.rename(columns=rename)

    if "MatchID" not in df.columns:
        df["MatchID"] = np.arange(1, len(df) + 1)
    if "TotalPts" not in df.columns:
        df["TotalPts"] = 0.0
    if "League" not in df.columns:
        df["League"] = "UNKNOWN"
    if "BestOf" not in df.columns:
        df["BestOf"] = np.where(
            np.maximum(pd.to_numeric(df["HomeSets"], errors="coerce"),
                       pd.to_numeric(df["AwaySets"], errors="coerce")) >= 4, 7, 5
        )

    for c in ["Timestamp", "BestOf", "HomeSets", "AwaySets", "TotalPts"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["Timestamp", "BestOf", "HomeSets", "AwaySets"]).copy()
    df["Timestamp"] = df["Timestamp"].astype("int64")
    df["BestOf"] = df["BestOf"].astype(int)
    df["HomeSets"] = df["HomeSets"].astype(int)
    df["AwaySets"] = df["AwaySets"].astype(int)
    df["TotalPts"] = df["TotalPts"].fillna(0.0).astype(float)
    df["League"] = df["League"].map(norm_league)
    df["HomeTeam"] = df["HomeTeam"].map(norm_name)
    df["AwayTeam"] = df["AwayTeam"].map(norm_name)

    df = df[
        df["HomeTeam"].ne("") & df["AwayTeam"].ne("") &
        df["HomeTeam"].ne(df["AwayTeam"]) &
        df["BestOf"].isin([5, 7]) &
        df["HomeSets"].ne(df["AwaySets"]) &
        df["HomeSets"].ge(0) & df["AwaySets"].ge(0)
    ].copy()

    wins_needed = np.where(df["BestOf"].eq(7), 4, 3)
    df = df[df[["HomeSets", "AwaySets"]].max(axis=1).to_numpy() == wins_needed].copy()

    mid = pd.to_numeric(df["MatchID"], errors="coerce").fillna(0)
    df["_mid"] = mid
    has_id = df["_mid"].gt(0)
    a = df[has_id].drop_duplicates("_mid", keep="last")
    b = df[~has_id].drop_duplicates(
        ["Timestamp", "League", "HomeTeam", "AwayTeam", "HomeSets", "AwaySets"], keep="last"
    )
    df = pd.concat([a, b], ignore_index=True).drop(columns=["_mid"])
    df = df.sort_values(["Timestamp", "MatchID"], kind="mergesort").reset_index(drop=True)

    banned = banned_leagues if banned_leagues is not None else load_banned_leagues()
    if banned:
        before = len(df)
        df = df[~df["League"].isin(banned)].copy()
        print(f"V22 banned-league filter: removed {before - len(df):,} rows.")

    df["LeagueGroup"] = df["League"].map(league_group)
    return df.reset_index(drop=True)


def build_tt_features_v22(
    raw: pd.DataFrame,
    min_player_games: int = 8,
    session_gap_sec: int = 14400,
) -> pd.DataFrame:
    """Fast O(N) timestamp-batched zero-leakage V22 feature builder (301 num + 2 cat)."""
    raw = raw.copy()
    if "LeagueGroup" not in raw.columns:
        raw["LeagueGroup"] = raw["League"].map(league_group)
    raw = raw.sort_values(["Timestamp", "MatchID"], kind="mergesort").reset_index(drop=True)

    n = len(raw)
    ts_arr = raw["Timestamp"].values.astype(np.int64)
    bo_arr = raw["BestOf"].values.astype(np.int32)
    lg_arr = raw["League"].values
    h_arr = raw["HomeTeam"].values
    a_arr = raw["AwayTeam"].values
    hs_arr = raw["HomeSets"].values.astype(np.int32)
    as_arr = raw["AwaySets"].values.astype(np.int32)
    pts_arr = raw["TotalPts"].values.astype(np.float32)

    feats = np.zeros((n, len(TT_FEATURES_V22)), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)

    elo_slow, elo_fast, mov_elo, lg_elo = {}, {}, {}, {}
    set_elo, elo_peak, g2_vol, bt_str = {}, {}, {}, {}
    rd_map, games_cnt, lg_games_cnt = {}, {}, {}

    # V22 Kalman Filter (mu, var, velocity) & Point-Closeness Elo
    kal_mu, kal_var, kal_vel = {}, {}, {}
    pt_elo = {}
    last10_close = {}

    MU0, SIGMA0, BETA, TAU = 25.0, 25.0 / 3.0, 25.0 / 6.0, 25.0 / 300.0
    TWO_BETA_SQ = 2.0 * BETA * BETA
    ts_mu, ts_sig = {}, {}
    sov_ema, sol_ema = {}, {}

    ema_wr, ema_ss = {}, {}
    last20_w, last20_res, last20_swept = {}, {}, {}
    last10_nsd, last10_opp, last10_ss = {}, {}, {}
    last10_sweep, last10_dec, last10_clutch, last10_pps = {}, {}, {}, {}

    fav_stats, dog_stats = {}, {}
    vs_str_stats, vs_wk_stats = {}, {}
    fav_shock_stats = {}
    tod_stats = {}

    rec_opps = {}
    wstreak_all, lstreak_all = {}, {}

    SC_PRIOR = [1.5, 2.2, 2.0, 2.0, 2.2, 1.5]
    SC_PRIOR_SUM = sum(SC_PRIOR)
    sc_counts = {}
    rec_res1_5, rec_res2_5 = {}, {}

    last_ts = {}
    sess_games, sess_sets, sess_wins, sess_ss_sum, sess_elo_chg = {}, {}, {}, {}, {}
    sess_lstreak, sess_wstreak, sess_opp_sum = {}, {}, {}
    ts_7d, ts_24h = {}, {}

    h2h, h2h_last5, h2h_v20 = {}, {}, {}
    lg_cnt, lg_pps_sum, lg_pps_cnt, lg_gap_ema = {}, {}, {}, {}
    lg_bo5_stats = {}

    EMA_ALPHA = 0.25
    H2H_HALF_LIFE_DAYS = 60.0
    SEVEN_DAYS_SEC = 604800
    ONE_DAY_SEC = 86400
    REMATCH_WINDOW_SEC = 43200

    i = 0
    while i < n:
        ts = int(ts_arr[i])
        j = i + 1
        while j < n and ts_arr[j] == ts:
            j += 1

        hour = (ts % 86400) / 3600.0
        tod_b = int(hour // 6) % 4
        h_sin = math.sin(2.0 * math.pi * hour / 24.0)
        h_cos = math.cos(2.0 * math.pi * hour / 24.0)
        batch_pre = []

        # --- 1. FEATURE EXTRACTION PASS ---
        for k in range(i, j):
            h, a, lg = h_arr[k], a_arr[k], lg_arr[k]
            h_g, a_g = games_cnt.get(h, 0), games_cnt.get(a, 0)

            h_sec_rest = max(0, ts - last_ts[h]) if h in last_ts else 172800
            a_sec_rest = max(0, ts - last_ts[a]) if a in last_ts else 172800
            h_days_rest = min(h_sec_rest / 86400.0, 60.0)
            a_days_rest = min(a_sec_rest / 86400.0, 60.0)

            h_rd = min(250.0, math.sqrt(rd_map.get(h, 250.0) ** 2 + 324.0 * h_days_rest))
            a_rd = min(250.0, math.sqrt(rd_map.get(a, 250.0) ** 2 + 324.0 * a_days_rest))
            rd_denom = math.sqrt(h_rd * h_rd + a_rd * a_rd + 1000.0)

            h_es, a_es = elo_slow.get(h, 1500.0), elo_slow.get(a, 1500.0)
            es_diff = h_es - a_es
            es_prob = 1.0 / (1.0 + 10.0 ** (-es_diff / 400.0))

            h_ef, a_ef = elo_fast.get(h, 1500.0), elo_fast.get(a, 1500.0)
            ef_diff = h_ef - a_ef
            ef_prob = 1.0 / (1.0 + 10.0 ** (-ef_diff / 400.0))

            h_mv, a_mv = mov_elo.get(h, 1500.0), mov_elo.get(a, 1500.0)
            mv_diff = h_mv - a_mv
            mv_set_prob = 1.0 / (1.0 + 10.0 ** (-mv_diff / 350.0))

            h_se, a_se = set_elo.get(h, 1500.0), set_elo.get(a, 1500.0)
            se_diff = h_se - a_se
            se_prob = 1.0 / (1.0 + 10.0 ** (-se_diff / 300.0))

            h_pe, a_pe = pt_elo.get(h, 1500.0), pt_elo.get(a, 1500.0)
            pe_diff = h_pe - a_pe
            pe_prob = 1.0 / (1.0 + 10.0 ** (-pe_diff / 350.0))

            h_bt, a_bt = bt_str.get(h, 0.0), bt_str.get(a, 0.0)
            bt_diff = h_bt - a_bt
            bt_prob = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, bt_diff))))

            h_le, a_le = lg_elo.get((lg, h), 1500.0), lg_elo.get((lg, a), 1500.0)
            le_diff = h_le - a_le
            le_prob = 1.0 / (1.0 + 10.0 ** (-le_diff / 400.0))

            # V22 Kalman pre-match state (predict step with time-scaled process noise)
            h_km = kal_mu.get(h, 0.0)
            a_km = kal_mu.get(a, 0.0)
            h_kv = min(4.0, kal_var.get(h, 1.5) + 0.015 * h_days_rest)
            a_kv = min(4.0, kal_var.get(a, 1.5) + 0.015 * a_days_rest)
            h_kvel = kal_vel.get(h, 0.0)
            a_kvel = kal_vel.get(a, 0.0)
            km_diff = h_km - a_km
            k_z = km_diff / math.sqrt(h_kv + a_kv + 1.0)
            k_prob = _norm_cdf(k_z)

            h_tm, a_tm = ts_mu.get(h, MU0), ts_mu.get(a, MU0)
            h_ts, a_ts = ts_sig.get(h, SIGMA0), ts_sig.get(a, SIGMA0)
            ts_mu_diff = h_tm - a_tm
            ts_sig_joint = math.sqrt(h_ts * h_ts + a_ts * a_ts + TWO_BETA_SQ)
            ts_z = ts_mu_diff / ts_sig_joint
            ts_p = _norm_cdf(ts_z)

            batch_pre.append((
                h_rd, a_rd, h_sec_rest, a_sec_rest,
                h_es, a_es, es_prob, h_ef, a_ef, ef_prob,
                h_mv, a_mv, mv_set_prob, h_se, a_se, se_prob,
                h_pe, a_pe, pe_prob, h_bt, a_bt, bt_prob,
                h_le, a_le, le_prob, h_tm, a_tm,
                h_km, a_km, h_kv, a_kv, k_prob,
            ))

            if h in ts_7d:
                qh7 = ts_7d[h]
                while qh7 and (ts - qh7[0]) > SEVEN_DAYS_SEC:
                    qh7.popleft()
                h_7d = len(qh7)
            else:
                h_7d = 0
            if a in ts_7d:
                qa7 = ts_7d[a]
                while qa7 and (ts - qa7[0]) > SEVEN_DAYS_SEC:
                    qa7.popleft()
                a_7d = len(qa7)
            else:
                a_7d = 0

            if h in ts_24h:
                qh24 = ts_24h[h]
                while qh24 and (ts - qh24[0][0]) > ONE_DAY_SEC:
                    qh24.popleft()
                h_24g, h_24s = len(qh24), sum(x[1] for x in qh24)
            else:
                h_24g, h_24s = 0, 0
            if a in ts_24h:
                qa24 = ts_24h[a]
                while qa24 and (ts - qa24[0][0]) > ONE_DAY_SEC:
                    qa24.popleft()
                a_24g, a_24s = len(qa24), sum(x[1] for x in qa24)
            else:
                a_24g, a_24s = 0, 0

            if h_g < min_player_games or a_g < min_player_games:
                continue
            valid_mask[k] = True

            lc = lg_cnt.get(lg, 0)
            l_pps = (lg_pps_sum[lg] / lg_pps_cnt[lg]) if lg_pps_cnt.get(lg, 0) >= 20 else 18.5
            l_gap = lg_gap_ema.get(lg, 80.0)
            lb5 = lg_bo5_stats.get(lg)
            l_ov35, l_sw = ((lb5[1] + 7.0) / (lb5[0] + 10.0), (lb5[2] + 3.0) / (lb5[0] + 10.0)) if lb5 else (0.70, 0.30)

            h_lg_g, a_lg_g = math.log1p(lg_games_cnt.get((lg, h), 0)), math.log1p(lg_games_cnt.get((lg, a), 0))
            h_mom, a_mom = h_ef - h_es, a_ef - a_es
            h_cons, a_cons = h_tm - 3.0 * h_ts, a_tm - 3.0 * a_ts
            h_g2v, a_g2v = g2_vol.get(h, 0.25), g2_vol.get(a, 0.25)
            h_pgap, a_pgap = h_es - elo_peak.get(h, h_es), a_es - elo_peak.get(a, a_es)

            hw_list, aw_list = list(last20_w[h]), list(last20_w[a])
            h_w20, a_w20 = sum(hw_list) / len(hw_list), sum(aw_list) / len(aw_list)
            h_w10, a_w10 = sum(hw_list[-10:]) / min(len(hw_list), 10), sum(aw_list[-10:]) / min(len(aw_list), 10)
            h_w5, a_w5 = sum(hw_list[-5:]) / min(len(hw_list), 5), sum(aw_list[-5:]) / min(len(aw_list), 5)
            h_w3, a_w3 = sum(hw_list[-3:]) / min(len(hw_list), 3), sum(aw_list[-3:]) / min(len(aw_list), 3)

            hr_list, ar_list = list(last20_res[h]), list(last20_res[a])
            h_res20, a_res20 = sum(hr_list) / len(hr_list), sum(ar_list) / len(ar_list)
            h_res10, a_res10 = sum(hr_list[-10:]) / min(len(hr_list), 10), sum(ar_list[-10:]) / min(len(ar_list), 10)
            h_res5, a_res5 = sum(hr_list[-5:]) / min(len(hr_list), 5), sum(ar_list[-5:]) / min(len(ar_list), 5)

            h_zr20, a_zr20 = sum(last20_swept[h]) / len(last20_swept[h]), sum(last20_swept[a]) / len(last20_swept[a])
            h_ss_std10, a_ss_std10 = _fast_std(last10_ss[h]), _fast_std(last10_ss[a])

            hfs, afs = fav_shock_stats.get(h), fav_shock_stats.get(a)
            h_fav_shock = (hfs[1] + 0.5) / (hfs[0] + 5.0) if hfs else 0.10
            a_fav_shock = (afs[1] + 0.5) / (afs[0] + 5.0) if afs else 0.10

            ho_map, ao_map = rec_opps.get(h), rec_opps.get(a)
            if ho_map and ao_map:
                shared = ho_map.keys() & ao_map.keys()
                co_cnt = len(shared)
                if co_cnt > 0:
                    h_co_ss = sum(ho_map[o] for o in shared) / co_cnt
                    a_co_ss = sum(ao_map[o] for o in shared) / co_cnt
                    co_edge = (h_co_ss - a_co_ss) * min(co_cnt / 3.0, 1.0)
                else:
                    h_co_ss, a_co_ss, co_edge = 0.5, 0.5, 0.0
            else:
                co_cnt, h_co_ss, a_co_ss, co_edge = 0, 0.5, 0.5, 0.0

            h_ws_all, a_ws_all = float(wstreak_all.get(h, 0)), float(wstreak_all.get(a, 0))
            h_ls_all, a_ls_all = float(lstreak_all.get(h, 0)), float(lstreak_all.get(a, 0))

            hnsd_q, ansd_q = last10_nsd[h], last10_nsd[a]
            h_nsd10, a_nsd10 = sum(hnsd_q) / len(hnsd_q), sum(ansd_q) / len(ansd_q)
            h_vol10, a_vol10 = _fast_std(hnsd_q), _fast_std(ansd_q)

            h_opp10, a_opp10 = sum(last10_opp[h]) / len(last10_opp[h]), sum(last10_opp[a]) / len(last10_opp[a])
            h_sw10, a_sw10 = sum(last10_sweep[h]) / len(last10_sweep[h]), sum(last10_sweep[a]) / len(last10_sweep[a])
            h_dec10, a_dec10 = sum(last10_dec[h]) / len(last10_dec[h]), sum(last10_dec[a]) / len(last10_dec[a])

            hcl_q, acl_q = last10_clutch[h], last10_clutch[a]
            h_cl10 = (sum(hcl_q) / len(hcl_q)) if len(hcl_q) >= 2 else 0.5
            a_cl10 = (sum(acl_q) / len(acl_q)) if len(acl_q) >= 2 else 0.5

            hpps_q, apps_q = last10_pps[h], last10_pps[a]
            h_pps10 = (sum(hpps_q) / len(hpps_q)) if hpps_q else l_pps
            a_pps10 = (sum(apps_q) / len(apps_q)) if apps_q else l_pps

            hcl10_q, acl10_q = last10_close[h], last10_close[a]
            h_close10 = (sum(hcl10_q) / len(hcl10_q)) if hcl10_q else 1.0
            a_close10 = (sum(acl10_q) / len(acl10_q)) if acl10_q else 1.0

            h_ewr, a_ewr = ema_wr.get(h, 0.5), ema_wr.get(a, 0.5)
            h_ess, a_ess = ema_ss.get(h, 0.5), ema_ss.get(a, 0.5)
            h_sov, a_sov = sov_ema.get(h, MU0), sov_ema.get(a, MU0)
            h_sol, a_sol = sol_ema.get(h, MU0), sol_ema.get(a, MU0)

            hf, af = fav_stats.get(h), fav_stats.get(a)
            h_fav_wr, h_fav_sw = ((hf[1] + 2.6) / (hf[0] + 4.0), (hf[2] + 1.0) / (hf[0] + 4.0)) if hf else (0.65, 0.25)
            a_fav_wr, a_fav_sw = ((af[1] + 2.6) / (af[0] + 4.0), (af[2] + 1.0) / (af[0] + 4.0)) if af else (0.65, 0.25)

            hd, ad = dog_stats.get(h), dog_stats.get(a)
            h_dog_r1, h_dog_r2 = ((hd[1] + 3.0) / (hd[0] + 4.0), (hd[2] + 2.0) / (hd[0] + 4.0)) if hd else (0.75, 0.50)
            a_dog_r1, a_dog_r2 = ((ad[1] + 3.0) / (ad[0] + 4.0), (ad[2] + 2.0) / (ad[0] + 4.0)) if ad else (0.75, 0.50)

            hs_st, as_st = vs_str_stats.get(h), vs_str_stats.get(a)
            h_vs_str_wr = (hs_st[1] + 1.4) / (hs_st[0] + 4.0) if hs_st else 0.35
            h_vs_str_r1 = (hs_st[2] + 3.0) / (hs_st[0] + 4.0) if hs_st else 0.75
            h_vs_str_r2 = (hs_st[3] + 2.0) / (hs_st[0] + 4.0) if hs_st else 0.50
            a_vs_str_wr = (as_st[1] + 1.4) / (as_st[0] + 4.0) if as_st else 0.35
            a_vs_str_r1 = (as_st[2] + 3.0) / (as_st[0] + 4.0) if as_st else 0.75
            a_vs_str_r2 = (as_st[3] + 2.0) / (as_st[0] + 4.0) if as_st else 0.50

            hw_st, aw_st = vs_wk_stats.get(h), vs_wk_stats.get(a)
            h_vs_wk_wr, h_vs_wk_sw = ((hw_st[1] + 2.6) / (hw_st[0] + 4.0), (hw_st[2] + 1.0) / (hw_st[0] + 4.0)) if hw_st else (0.65, 0.25)
            a_vs_wk_wr, a_vs_wk_sw = ((aw_st[1] + 2.6) / (aw_st[0] + 4.0), (aw_st[2] + 1.0) / (aw_st[0] + 4.0)) if aw_st else (0.65, 0.25)

            htod, atod = tod_stats.get((h, tod_b)), tod_stats.get((a, tod_b))
            h_tod_wr = (htod[1] + 2.0) / (htod[0] + 4.0) if htod else 0.50
            a_tod_wr = (atod[1] + 2.0) / (atod[0] + 4.0) if atod else 0.50
            min_tod_g = math.log1p(min(htod[0] if htod else 0, atod[0] if atod else 0))

            hsc, asc = sc_counts.get(h), sc_counts.get(a)
            hp = [(hsc[c] + SC_PRIOR[c]) / (sum(hsc) + SC_PRIOR_SUM) for c in range(6)] if hsc is not None else [c / SC_PRIOR_SUM for c in SC_PRIOR]
            ap = [(asc[c] + SC_PRIOR[c]) / (sum(asc) + SC_PRIOR_SUM) for c in range(6)] if asc is not None else [c / SC_PRIOR_SUM for c in SC_PRIOR]

            h_res1, a_res1 = 1.0 - hp[5], 1.0 - ap[5]
            h_res2, a_res2 = hp[0] + hp[1] + hp[2] + hp[3], ap[0] + ap[1] + ap[2] + ap[3]
            h_swt, a_swt = hp[0], ap[0]

            hr1_5 = sum(rec_res1_5[h]) / len(rec_res1_5[h]) if h in rec_res1_5 else 0.85
            ar1_5 = sum(rec_res1_5[a]) / len(rec_res1_5[a]) if a in rec_res1_5 else 0.85
            hr2_5 = sum(rec_res2_5[h]) / len(rec_res2_5[h]) if h in rec_res2_5 else 0.66
            ar2_5 = sum(rec_res2_5[a]) / len(rec_res2_5[a]) if a in rec_res2_5 else 0.66

            p_h_swept, p_a_swept = 0.5 * (hp[5] + a_swt), 0.5 * (ap[5] + h_swt)
            ana_h_p25, ana_a_p25 = max(0.01, min(0.99, 1.0 - p_h_swept)), max(0.01, min(0.99, 1.0 - p_a_swept))
            ana_h_p15 = max(0.01, min(0.99, 0.5 * (h_res2 + (1.0 - (ap[0] + ap[1])))))
            ana_a_p15 = max(0.01, min(0.99, 0.5 * (a_res2 + (1.0 - (hp[0] + hp[1])))))
            ana_ov35 = max(0.01, min(0.99, 1.0 - (p_h_swept + p_a_swept) * 0.85))

            if h in last_ts and h_sec_rest < session_gap_sec:
                h_sg, h_ssets = sess_games[h], sess_sets[h]
                h_swr = (sess_wins[h] + 0.5) / (h_sg + 1.0)
                h_sss = sess_ss_sum[h] / h_sg if h_sg > 0 else 0.5
                h_sechg, h_sls, h_sws = sess_elo_chg[h], sess_lstreak[h], sess_wstreak[h]
                h_sopp = sess_opp_sum[h] / h_sg if h_sg > 0 else 1500.0
            else:
                h_sg, h_ssets, h_swr, h_sss, h_sechg, h_sls, h_sws, h_sopp = 0, 0, 0.5, 0.5, 0.0, 0, 0, 1500.0

            if a in last_ts and a_sec_rest < session_gap_sec:
                a_sg, a_ssets = sess_games[a], sess_sets[a]
                a_swr = (sess_wins[a] + 0.5) / (a_sg + 1.0)
                a_sss = sess_ss_sum[a] / a_sg if a_sg > 0 else 0.5
                a_sechg, a_sls, a_sws = sess_elo_chg[a], sess_lstreak[a], sess_wstreak[a]
                a_sopp = sess_opp_sum[a] / a_sg if a_sg > 0 else 1500.0
            else:
                a_sg, a_ssets, a_swr, a_sss, a_sechg, a_sls, a_sws, a_sopp = 0, 0, 0.5, 0.5, 0.0, 0, 0, 1500.0

            h_tilt = 1.0 if (h_sg >= 2 and h_sls >= 2) else 0.0
            a_tilt = 1.0 if (a_sg >= 2 and a_sls >= 2) else 0.0
            h_mins, a_mins = min(h_sec_rest / 60.0, 1440.0), min(a_sec_rest / 60.0, 1440.0)
            h_b2b, a_b2b = (1.0 if h_sec_rest <= 2400 else 0.0), (1.0 if a_sec_rest <= 2400 else 0.0)
            h_fat_idx = h_ssets / (h_mins + 15.0)
            a_fat_idx = a_ssets / (a_mins + 15.0)

            # V22 Archetype, Clash, Divergence & Fatigue-Adjusted Skill
            h_grit = 0.45 * h_res1 + 0.30 * h_dog_r1 + 0.25 * h_cl10
            a_grit = 0.45 * a_res1 + 0.30 * a_dog_r1 + 0.25 * a_cl10
            h_coll = 0.40 * h_zr20 + 0.35 * h_fav_shock + 0.25 * h_ss_std10
            a_coll = 0.40 * a_zr20 + 0.35 * a_fav_shock + 0.25 * a_ss_std10
            h_clash = h_coll * a_swt
            a_clash = a_coll * h_swt
            h_ef_div = h_w10 - (1.0 / (1.0 + 10.0 ** ((h_opp10 - h_es) / 400.0)))
            a_ef_div = a_w10 - (1.0 / (1.0 + 10.0 ** ((a_opp10 - a_es) / 400.0)))
            h_fat_elo = h_es - 18.0 * h_fat_idx - 1.2 * max(0, h_24s - 12)
            a_fat_elo = a_es - 18.0 * a_fat_idx - 1.2 * max(0, a_24s - 12)
            h_sos_wr = h_w10 + (h_opp10 - 1500.0) / 800.0
            a_sos_wr = a_w10 + (a_opp10 - 1500.0) / 800.0

            if h < a:
                rec, q5, hv = h2h.get((h, a)), h2h_last5.get((h, a)), h2h_v20.get((h, a))
                h2h_l5_wr = (sum(x[0] for x in q5) + 0.5) / (len(q5) + 1.0) if q5 else 0.5
                h2h_l5_ss = (sum(x[1] for x in q5) + 0.5) / (len(q5) + 1.0) if q5 else 0.5
                h2h_se = (hv[1] / (hv[0] + 2.0)) if hv else 0.0
                h2h_str = float(hv[2]) if hv else 0.0
                if rec:
                    hm = rec[0]
                    h2h_wr, h2h_ss = (rec[1] + 1.0) / (hm + 2.0), (rec[2] + 1.0) / (hm + 2.0)
                    gap_sec = max(0, ts - rec[6])
                    gap_d = min(gap_sec / 86400.0, 365.0)
                    dec = math.exp(-gap_d / H2H_HALF_LIFE_DAYS)
                    ew = rec[3] * dec
                    h2h_dwr, h2h_dss = (rec[4] * dec + 0.5) / (ew + 1.0), (rec[5] * dec + 0.5) / (ew + 1.0)
                    is_rematch, rem_won, rem_nsd = (1.0, (1.0 if rec[7] > 0.5 else -1.0), rec[8]) if (0 < gap_sec <= REMATCH_WINDOW_SEC) else (0.0, 0.0, 0.0)
                    b5n = rec[9]
                    h2h_ov35, h2h_sets = (rec[10] + 2.1) / (b5n + 3.0), (rec[11] + 11.7) / (b5n + 3.0)
                    h2h_hr1, h2h_ar1 = (rec[12] + 2.55) / (b5n + 3.0), (rec[13] + 2.55) / (b5n + 3.0)
                    h2h_hr2, h2h_ar2 = (rec[14] + 1.98) / (b5n + 3.0), (rec[15] + 1.98) / (b5n + 3.0)
                else:
                    hm, h2h_wr, h2h_ss, h2h_dwr, h2h_dss, gap_d = 0, 0.5, 0.5, 0.5, 0.5, 365.0
                    is_rematch, rem_won, rem_nsd = 0.0, 0.0, 0.0
                    h2h_ov35, h2h_sets, h2h_hr1, h2h_ar1, h2h_hr2, h2h_ar2 = 0.70, 3.9, 0.85, 0.85, 0.66, 0.66
            else:
                rec, q5, hv = h2h.get((a, h)), h2h_last5.get((a, h)), h2h_v20.get((a, h))
                h2h_l5_wr = 1.0 - ((sum(x[0] for x in q5) + 0.5) / (len(q5) + 1.0)) if q5 else 0.5
                h2h_l5_ss = 1.0 - ((sum(x[1] for x in q5) + 0.5) / (len(q5) + 1.0)) if q5 else 0.5
                h2h_se = -(hv[1] / (hv[0] + 2.0)) if hv else 0.0
                h2h_str = -float(hv[2]) if hv else 0.0
                if rec:
                    hm = rec[0]
                    h2h_wr, h2h_ss = 1.0 - ((rec[1] + 1.0) / (hm + 2.0)), 1.0 - ((rec[2] + 1.0) / (hm + 2.0))
                    gap_sec = max(0, ts - rec[6])
                    gap_d = min(gap_sec / 86400.0, 365.0)
                    dec = math.exp(-gap_d / H2H_HALF_LIFE_DAYS)
                    ew = rec[3] * dec
                    h2h_dwr, h2h_dss = 1.0 - ((rec[4] * dec + 0.5) / (ew + 1.0)), 1.0 - ((rec[5] * dec + 0.5) / (ew + 1.0))
                    is_rematch, rem_won, rem_nsd = (1.0, (-1.0 if rec[7] > 0.5 else 1.0), -rec[8]) if (0 < gap_sec <= REMATCH_WINDOW_SEC) else (0.0, 0.0, 0.0)
                    b5n = rec[9]
                    h2h_ov35, h2h_sets = (rec[10] + 2.1) / (b5n + 3.0), (rec[11] + 11.7) / (b5n + 3.0)
                    h2h_hr1, h2h_ar1 = (rec[13] + 2.55) / (b5n + 3.0), (rec[12] + 2.55) / (b5n + 3.0)
                    h2h_hr2, h2h_ar2 = (rec[15] + 1.98) / (b5n + 3.0), (rec[14] + 1.98) / (b5n + 3.0)
                else:
                    hm, h2h_wr, h2h_ss, h2h_dwr, h2h_dss, gap_d = 0, 0.5, 0.5, 0.5, 0.5, 365.0
                    is_rematch, rem_won, rem_nsd = 0.0, 0.0, 0.0
                    h2h_ov35, h2h_sets, h2h_hr1, h2h_ar1, h2h_hr2, h2h_ar2 = 0.70, 3.9, 0.85, 0.85, 0.66, 0.66

            h2h_surp = (h2h_dwr - es_prob) * min(hm / 5.0, 1.0)

            feats[k] = (
                # 1. SYM_FEATURES (42)
                math.log1p(lc), l_pps, l_gap, l_ov35, l_sw,
                h_rd + a_rd, h_vol10 + a_vol10, ts_sig_joint,
                abs(es_diff), abs(mv_diff), abs(ts_mu_diff),
                min(h_res1, a_res1), min(h_res2, a_res2), max(h_swt, a_swt),
                min(hr1_5, ar1_5), min(hr2_5, ar2_5),
                math.log1p(hm), gap_d, h2h_ov35, h2h_sets,
                is_rematch, 0.5 * (h_pps10 + a_pps10), h_sin, h_cos, ana_ov35,
                min(h_lg_g, a_lg_g), max(h_24s, a_24s),
                h_g2v + a_g2v, abs(se_diff), abs(h2h_str), min_tod_g,
                math.log1p(co_cnt), max(h_zr20, a_zr20), max(h_ss_std10, a_ss_std10), abs(bt_diff),
                h_kv + a_kv, abs(km_diff), abs(h_kvel - a_kvel),
                abs(pe_diff), min(h_grit, a_grit), max(h_coll, a_coll), max(h_clash, a_clash),
                # 2. PAIR_FEATURES (90 pairs = 180)
                h_es, a_es, h_ef, a_ef, h_mom, a_mom, h_mv, a_mv, h_le, a_le,
                h_rd, a_rd, math.log1p(h_g), math.log1p(a_g),
                h_tm, a_tm, h_ts, a_ts, h_cons, a_cons,
                h_ewr, a_ewr, h_ess, a_ess,
                h_w3, a_w3, h_w10, a_w10, h_w20, a_w20,
                h_w3 - h_w20, a_w3 - a_w20,
                h_nsd10, a_nsd10, h_vol10, a_vol10,
                h_opp10, a_opp10, h_res10, a_res10, h_sw10, a_sw10,
                h_dec10, a_dec10, h_cl10, a_cl10,
                h_sov, a_sov, h_sol, a_sol,
                hp[0], ap[0], hp[1], ap[1], hp[2], ap[2],
                hp[3], ap[3], hp[4], ap[4], hp[5], ap[5],
                h_res1, a_res1, h_res2, a_res2,
                hr1_5, ar1_5, hr2_5, ar2_5,
                ana_h_p15, ana_a_p15, ana_h_p25, ana_a_p25,
                h2h_hr1, h2h_ar1, h2h_hr2, h2h_ar2,
                h_sg, a_sg, h_ssets, a_ssets, h_sss, a_sss,
                h_sechg, a_sechg, h_sls, a_sls, h_tilt, a_tilt,
                h_mins, a_mins, h_b2b, a_b2b, h_7d, a_7d, h_pps10, a_pps10,
                h_lg_g, a_lg_g, h_fav_wr, a_fav_wr, h_fav_sw, a_fav_sw,
                h_dog_r1, a_dog_r1, h_dog_r2, a_dog_r2,
                h_swr, a_swr, h_sws, a_sws, h_24g, a_24g, h_24s, a_24s, h_w5, a_w5,
                h_se, a_se, h_g2v, a_g2v,
                h_vs_str_wr, a_vs_str_wr, h_vs_str_r1, a_vs_str_r1, h_vs_str_r2, a_vs_str_r2,
                h_vs_wk_wr, a_vs_wk_wr, h_vs_wk_sw, a_vs_wk_sw,
                h_res5, a_res5, h_res20, a_res20,
                h_sopp, a_sopp, h_tod_wr, a_tod_wr, h_pgap, a_pgap,
                h_bt, a_bt, h_zr20, a_zr20, h_ss_std10, a_ss_std10,
                h_fav_shock, a_fav_shock, h_co_ss, a_co_ss,
                h_ws_all, a_ws_all, h_ls_all, a_ls_all, h_fat_idx, a_fat_idx,
                h_km, a_km, h_kv, a_kv, h_kvel, a_kvel,
                h_pe, a_pe, h_close10, a_close10,
                h_grit, a_grit, h_coll, a_coll, h_clash, a_clash,
                h_ef_div, a_ef_div, h_fat_elo, a_fat_elo, h_sos_wr, a_sos_wr,
                # 3. NEG_FEATURES (65)
                es_diff, es_diff / rd_denom, ef_diff, h_mom - a_mom,
                mv_diff, mv_diff / rd_denom, le_diff, es_diff - le_diff,
                h_rd - a_rd, ts_mu_diff, h_cons - a_cons, ts_z,
                h_ewr - a_ewr, h_ess - a_ess, h_w3 - a_w3, h_w10 - a_w10, h_w20 - a_w20, h_nsd10 - a_nsd10,
                h_opp10 - a_opp10, h_res10 - a_res10, h_sw10 - a_sw10, h_sov - a_sov, h_sol - a_sol,
                h_res1 - a_res1, h_res2 - a_res2,
                h_sg - a_sg, h_ssets - a_ssets, h_sss - a_sss,
                h_mins - a_mins, h_7d - a_7d,
                h2h_surp, rem_won, rem_nsd,
                h_lg_g - a_lg_g, h_fav_wr - a_fav_wr, h_dog_r1 - a_dog_r1, h_dog_r2 - a_dog_r2,
                h_swr - a_swr, h_sws - a_sws, h_w5 - a_w5,
                se_diff, h_g2v - a_g2v, h_vs_str_wr - a_vs_str_wr, h_vs_str_r1 - a_vs_str_r1, h_vs_str_r2 - a_vs_str_r2,
                h_vs_wk_wr - a_vs_wk_wr, h_res5 - a_res5, h_res20 - a_res20, h_tod_wr - a_tod_wr,
                h2h_se, h2h_str,
                bt_diff, h_zr20 - a_zr20, h_ss_std10 - a_ss_std10,
                co_edge, (h_ws_all - h_ls_all) - (a_ws_all - a_ls_all),
                km_diff, k_z, h_kvel - a_kvel,
                pe_diff, h_grit - a_grit, h_coll - a_coll,
                h_clash - a_clash, h_fat_elo - a_fat_elo, h_sos_wr - a_sos_wr,
                # 4. COMP_FEATURES (14)
                es_prob, mv_set_prob, le_prob, ts_p,
                h2h_wr, h2h_ss, h2h_dwr, h2h_dss,
                h2h_l5_wr, h2h_l5_ss, se_prob, bt_prob,
                k_prob, pe_prob,
            )

        # --- 2. BATCH STATE UPDATE PASS ---
        for b_idx, k in enumerate(range(i, j)):
            h, a, lg = h_arr[k], a_arr[k], lg_arr[k]
            bo = int(bo_arr[k])
            sets_to_win = 4.0 if bo == 7 else 3.0
            hs, as_ = int(hs_arr[k]), int(as_arr[k])
            tot_sets = hs + as_
            tot_pts = float(pts_arr[k])

            (
                h_rd, a_rd, h_sec_rest, a_sec_rest,
                h_es, a_es, es_prob, h_ef, a_ef, ef_prob,
                h_mv, a_mv, mv_set_prob, h_se, a_se, se_prob,
                h_pe, a_pe, pe_prob, h_bt, a_bt, bt_prob,
                h_le, a_le, le_prob, h_tm, a_tm,
                h_km, a_km, h_kv, a_kv, k_prob,
            ) = batch_pre[b_idx]

            h_won = 1.0 if hs > as_ else 0.0
            h_ss, a_ss = hs / tot_sets, as_ / tot_sets
            norm_sd = (hs - as_) / sets_to_win
            h_sweep = 1.0 if (hs > as_ and as_ == 0) else 0.0
            a_sweep = 1.0 if (as_ > hs and hs == 0) else 0.0
            h_swept = 1.0 if hs == 0 else 0.0
            a_swept = 1.0 if as_ == 0 else 0.0
            is_decider = 1.0 if (tot_sets == (7 if bo == 7 else 5)) else 0.0
            set_res = h_ss - mv_set_prob

            k_slow_h, k_slow_a = 10.0 + 14.0 * (h_rd / 250.0), 10.0 + 14.0 * (a_rd / 250.0)
            k_mov_h, k_mov_a = 20.0 + 24.0 * (h_rd / 250.0), 20.0 + 24.0 * (a_rd / 250.0)

            delta_slow_h, delta_slow_a = k_slow_h * (h_won - es_prob), -k_slow_a * (h_won - es_prob)
            new_h_es, new_a_es = elo_slow.get(h, 1500.0) + delta_slow_h, elo_slow.get(a, 1500.0) + delta_slow_a
            elo_slow[h], elo_slow[a] = new_h_es, new_a_es
            elo_peak[h], elo_peak[a] = max(elo_peak.get(h, 1500.0), new_h_es), max(elo_peak.get(a, 1500.0), new_a_es)

            delta_fast = 40.0 * (h_won - ef_prob)
            elo_fast[h], elo_fast[a] = elo_fast.get(h, 1500.0) + delta_fast, elo_fast.get(a, 1500.0) - delta_fast

            mov_elo[h], mov_elo[a] = mov_elo.get(h, 1500.0) + k_mov_h * set_res, mov_elo.get(a, 1500.0) - k_mov_a * set_res

            delta_set = 9.0 * (hs - tot_sets * se_prob)
            set_elo[h], set_elo[a] = set_elo.get(h, 1500.0) + delta_set, set_elo.get(a, 1500.0) - delta_set

            # V22 Point-Closeness Elo (weights decisive low-PPS wins higher than lucky deuce wins)
            l_pps_cur = (lg_pps_sum[lg] / lg_pps_cnt[lg]) if lg_pps_cnt.get(lg, 0) >= 20 else 18.5
            if tot_pts > 20.0:
                pps = tot_pts / tot_sets
                closeness = max(0.70, min(1.40, pps / max(l_pps_cur, 12.0)))
                dom_mult = max(0.65, min(1.35, 1.0 / closeness))
            else:
                closeness, dom_mult = 1.0, 1.0
            delta_pe = 28.0 * dom_mult * (h_ss - pe_prob)
            pt_elo[h], pt_elo[a] = pt_elo.get(h, 1500.0) + delta_pe, pt_elo.get(a, 1500.0) - delta_pe

            # V22 Kalman Filter Update (measurement = set-share surprise, tracks skill + velocity)
            s_tot = h_kv + a_kv + 1.0
            innov = (h_ss - k_prob) * 2.2
            kh = h_kv / s_tot
            ka = a_kv / s_tot
            dh = kh * innov
            da = -ka * innov
            kal_mu[h] = max(-8.0, min(8.0, h_km + dh))
            kal_mu[a] = max(-8.0, min(8.0, a_km + da))
            kal_var[h] = max(0.12, (1.0 - 0.35 * kh) * h_kv)
            kal_var[a] = max(0.12, (1.0 - 0.35 * ka) * a_kv)
            kal_vel[h] = 0.78 * kal_vel.get(h, 0.0) + 0.22 * dh
            kal_vel[a] = 0.78 * kal_vel.get(a, 0.0) + 0.22 * da

            bt_lr = 0.08 + 0.07 * (min(h_rd, a_rd) / 250.0)
            bt_grad = (h_ss - bt_prob)
            bt_str[h] = max(-6.0, min(6.0, bt_str.get(h, 0.0) + bt_lr * bt_grad))
            bt_str[a] = max(-6.0, min(6.0, bt_str.get(a, 0.0) - bt_lr * bt_grad))

            surp = abs(h_ss - se_prob)
            g2_vol[h], g2_vol[a] = 0.88 * g2_vol.get(h, 0.25) + 0.12 * surp, 0.88 * g2_vol.get(a, 0.25) + 0.12 * surp

            delta_lg = 24.0 * (h_won - le_prob)
            lg_elo[(lg, h)], lg_elo[(lg, a)] = lg_elo.get((lg, h), 1500.0) + delta_lg, lg_elo.get((lg, a), 1500.0) - delta_lg

            rd_map[h], rd_map[a] = max(35.0, h_rd * 0.94), max(35.0, a_rd * 0.94)

            h_m_cur, a_m_cur = ts_mu.get(h, MU0), ts_mu.get(a, MU0)
            h_s_cur = math.sqrt(ts_sig.get(h, SIGMA0) ** 2 + TAU * TAU)
            a_s_cur = math.sqrt(ts_sig.get(a, SIGMA0) ** 2 + TAU * TAU)
            c_val = math.sqrt(h_s_cur * h_s_cur + a_s_cur * a_s_cur + TWO_BETA_SQ)
            if h_won > 0.5:
                v, w = _trueskill_v_w((h_m_cur - a_m_cur) / c_val)
                ts_mu[h], ts_mu[a] = h_m_cur + (h_s_cur * h_s_cur / c_val) * v, a_m_cur - (a_s_cur * a_s_cur / c_val) * v
                sov_ema[h], sol_ema[a] = 0.85 * sov_ema.get(h, MU0) + 0.15 * a_tm, 0.85 * sol_ema.get(a, MU0) + 0.15 * h_tm
            else:
                v, w = _trueskill_v_w((a_m_cur - h_m_cur) / c_val)
                ts_mu[a], ts_mu[h] = a_m_cur + (a_s_cur * a_s_cur / c_val) * v, h_m_cur - (h_s_cur * h_s_cur / c_val) * v
                sov_ema[a], sol_ema[h] = 0.85 * sov_ema.get(a, MU0) + 0.15 * h_tm, 0.85 * sol_ema.get(h, MU0) + 0.15 * a_tm
            ts_sig[h] = max(1.2, h_s_cur * math.sqrt(max(0.05, 1.0 - (h_s_cur * h_s_cur / (c_val * c_val)) * w)))
            ts_sig[a] = max(1.2, a_s_cur * math.sqrt(max(0.05, 1.0 - (a_s_cur * a_s_cur / (c_val * c_val)) * w)))

            games_cnt[h], games_cnt[a] = games_cnt.get(h, 0) + 1, games_cnt.get(a, 0) + 1
            lg_games_cnt[(lg, h)], lg_games_cnt[(lg, a)] = lg_games_cnt.get((lg, h), 0) + 1, lg_games_cnt.get((lg, a), 0) + 1

            ema_wr[h], ema_wr[a] = (1.0 - EMA_ALPHA) * ema_wr.get(h, 0.5) + EMA_ALPHA * h_won, (1.0 - EMA_ALPHA) * ema_wr.get(a, 0.5) + EMA_ALPHA * (1.0 - h_won)
            ema_ss[h], ema_ss[a] = (1.0 - EMA_ALPHA) * ema_ss.get(h, 0.5) + EMA_ALPHA * h_ss, (1.0 - EMA_ALPHA) * ema_ss.get(a, 0.5) + EMA_ALPHA * a_ss

            h_r1_v, a_r1_v = (1.0 if hs >= 1 else 0.0), (1.0 if as_ >= 1 else 0.0)
            h_r2_v, a_r2_v = (1.0 if (hs - as_) >= -1 else 0.0), (1.0 if (as_ - hs) >= -1 else 0.0)

            if es_prob >= 0.40:
                fs = fav_shock_stats.get(h)
                fav_shock_stats[h] = [1.0, h_swept] if fs is None else [fs[0]*0.97+1.0, fs[1]*0.97+h_swept]
            if es_prob <= 0.60:
                fs = fav_shock_stats.get(a)
                fav_shock_stats[a] = [1.0, a_swept] if fs is None else [fs[0]*0.97+1.0, fs[1]*0.97+a_swept]

            if es_prob >= 0.55:
                st_f = fav_stats.get(h)
                fav_stats[h] = [1.0, h_won, h_sweep] if st_f is None else [st_f[0]*0.97+1.0, st_f[1]*0.97+h_won, st_f[2]*0.97+h_sweep]
                st_d = dog_stats.get(a)
                dog_stats[a] = [1.0, a_r1_v, a_r2_v] if st_d is None else [st_d[0]*0.97+1.0, st_d[1]*0.97+a_r1_v, st_d[2]*0.97+a_r2_v]
            elif es_prob <= 0.45:
                st_f = fav_stats.get(a)
                fav_stats[a] = [1.0, 1.0-h_won, a_sweep] if st_f is None else [st_f[0]*0.97+1.0, st_f[1]*0.97+(1.0-h_won), st_f[2]*0.97+a_sweep]
                st_d = dog_stats.get(h)
                dog_stats[h] = [1.0, h_r1_v, h_r2_v] if st_d is None else [st_d[0]*0.97+1.0, st_d[1]*0.97+h_r1_v, st_d[2]*0.97+h_r2_v]

            if h_es - a_es >= 30.0:
                s_w = vs_wk_stats.get(h)
                vs_wk_stats[h] = [1.0, h_won, h_sweep] if s_w is None else [s_w[0]*0.97+1.0, s_w[1]*0.97+h_won, s_w[2]*0.97+h_sweep]
                s_s = vs_str_stats.get(a)
                vs_str_stats[a] = [1.0, 1.0-h_won, a_r1_v, a_r2_v] if s_s is None else [s_s[0]*0.97+1.0, s_s[1]*0.97+(1.0-h_won), s_s[2]*0.97+a_r1_v, s_s[3]*0.97+a_r2_v]
            elif a_es - h_es >= 30.0:
                s_w = vs_wk_stats.get(a)
                vs_wk_stats[a] = [1.0, 1.0-h_won, a_sweep] if s_w is None else [s_w[0]*0.97+1.0, s_w[1]*0.97+(1.0-h_won), s_w[2]*0.97+a_sweep]
                s_s = vs_str_stats.get(h)
                vs_str_stats[h] = [1.0, h_won, h_r1_v, h_r2_v] if s_s is None else [s_s[0]*0.97+1.0, s_s[1]*0.97+h_won, s_s[2]*0.97+h_r1_v, s_s[3]*0.97+h_r2_v]

            for p, wp in ((h, h_won), (a, 1.0 - h_won)):
                tk = (p, tod_b)
                tv = tod_stats.get(tk)
                tod_stats[tk] = [1.0, wp] if tv is None else [tv[0]*0.98+1.0, tv[1]*0.98+wp]
                if wp > 0.5:
                    wstreak_all[p] = wstreak_all.get(p, 0) + 1
                    lstreak_all[p] = 0
                else:
                    lstreak_all[p] = lstreak_all.get(p, 0) + 1
                    wstreak_all[p] = 0

            for p, opp, p_ss in ((h, a, h_ss), (a, h, a_ss)):
                om = rec_opps.get(p)
                if om is None:
                    rec_opps[p] = {opp: p_ss}
                else:
                    if opp in om:
                        del om[opp]
                    elif len(om) >= 20:
                        del om[next(iter(om))]
                    om[opp] = p_ss

            for p in (h, a):
                if p not in last20_w:
                    last20_w[p] = deque(maxlen=20)
                    last20_res[p] = deque(maxlen=20)
                    last20_swept[p] = deque(maxlen=20)
                    last10_nsd[p] = deque(maxlen=10)
                    last10_opp[p] = deque(maxlen=10)
                    last10_ss[p] = deque(maxlen=10)
                    last10_sweep[p] = deque(maxlen=10)
                    last10_dec[p] = deque(maxlen=10)
                    last10_clutch[p] = deque(maxlen=10)
                    last10_pps[p] = deque(maxlen=10)
                    last10_close[p] = deque(maxlen=10)
                    rec_res1_5[p] = deque(maxlen=5)
                    rec_res2_5[p] = deque(maxlen=5)
                    ts_7d[p] = deque()
                    ts_24h[p] = deque()

            last20_w[h].append(h_won); last20_w[a].append(1.0 - h_won)
            last20_res[h].append(set_res); last20_res[a].append(-set_res)
            last20_swept[h].append(h_swept); last20_swept[a].append(a_swept)
            last10_nsd[h].append(norm_sd); last10_nsd[a].append(-norm_sd)
            last10_opp[h].append(a_es); last10_opp[a].append(h_es)
            last10_ss[h].append(h_ss); last10_ss[a].append(a_ss)
            last10_sweep[h].append(h_sweep); last10_sweep[a].append(a_sweep)
            last10_dec[h].append(is_decider); last10_dec[a].append(is_decider)
            if is_decider > 0.5:
                last10_clutch[h].append(h_won); last10_clutch[a].append(1.0 - h_won)

            rec_res1_5[h].append(h_r1_v); rec_res1_5[a].append(a_r1_v)
            rec_res2_5[h].append(h_r2_v); rec_res2_5[a].append(a_r2_v)

            if bo == 5 and (hs, as_) in SCORELINE_TO_IDX:
                for p, sc_i in ((h, SCORELINE_TO_IDX[(hs, as_)]), (a, SCORELINE_TO_IDX[(as_, hs)])):
                    arr = sc_counts.get(p)
                    if arr is None:
                        arr = [0.0] * 6
                        sc_counts[p] = arr
                    else:
                        for c_i in range(6):
                            arr[c_i] *= 0.96
                    arr[sc_i] += 1.0

                ov35_v, sw_v = (1.0 if tot_sets >= 4 else 0.0), (1.0 if min(hs, as_) == 0 else 0.0)
                lb5 = lg_bo5_stats.get(lg)
                if lb5 is None:
                    lg_bo5_stats[lg] = [1, ov35_v, sw_v]
                else:
                    lb5[0] += 1; lb5[1] += ov35_v; lb5[2] += sw_v

            if tot_pts > 20.0:
                pps = tot_pts / tot_sets
                last10_pps[h].append(pps); last10_pps[a].append(pps)
                last10_close[h].append(closeness); last10_close[a].append(closeness)
                lg_pps_sum[lg] = lg_pps_sum.get(lg, 0.0) + pps
                lg_pps_cnt[lg] = lg_pps_cnt.get(lg, 0) + 1
            lg_cnt[lg] = lg_cnt.get(lg, 0) + 1
            lg_gap_ema[lg] = 0.98 * lg_gap_ema.get(lg, 80.0) + 0.02 * abs(h_es - a_es)

            for p, won_p, ss_p, echg_p, sec_gap, opp_e in (
                (h, h_won, h_ss, delta_slow_h, h_sec_rest, a_es),
                (a, 1.0 - h_won, a_ss, delta_slow_a, a_sec_rest, h_es),
            ):
                if p not in last_ts or sec_gap >= session_gap_sec:
                    sess_games[p], sess_sets[p], sess_wins[p], sess_ss_sum[p], sess_elo_chg[p] = 1, tot_sets, won_p, ss_p, echg_p
                    sess_lstreak[p], sess_wstreak[p], sess_opp_sum[p] = (0 if won_p > 0.5 else 1), (1 if won_p > 0.5 else 0), opp_e
                else:
                    sess_games[p] += 1; sess_sets[p] += tot_sets; sess_wins[p] += won_p
                    sess_ss_sum[p] += ss_p; sess_elo_chg[p] += echg_p
                    sess_lstreak[p] = 0 if won_p > 0.5 else (sess_lstreak[p] + 1)
                    sess_wstreak[p] = (sess_wstreak[p] + 1) if won_p > 0.5 else 0
                    sess_opp_sum[p] += opp_e
                last_ts[p] = ts
                ts_7d[p].append(ts)
                ts_24h[p].append((ts, tot_sets))

            if h < a:
                key = (h, a)
                p1_w, p1_ss, p1_nsd, p1_res = h_won, h_ss, norm_sd, set_res
                r1_1, r1_2, r2_1, r2_2 = h_r1_v, a_r1_v, h_r2_v, a_r2_v
            else:
                key = (a, h)
                p1_w, p1_ss, p1_nsd, p1_res = 1.0 - h_won, a_ss, -norm_sd, -set_res
                r1_1, r1_2, r2_1, r2_2 = a_r1_v, h_r1_v, a_r2_v, h_r2_v

            if key not in h2h_last5:
                h2h_last5[key] = deque(maxlen=5)
            h2h_last5[key].append((p1_w, p1_ss))

            hv = h2h_v20.get(key)
            if hv is None:
                h2h_v20[key] = [1.0, p1_res, 1 if p1_w > 0.5 else -1]
            else:
                hv[0] = hv[0] * 0.92 + 1.0; hv[1] = hv[1] * 0.92 + p1_res
                hv[2] = ((hv[2] + 1) if hv[2] > 0 else 1) if p1_w > 0.5 else ((hv[2] - 1) if hv[2] < 0 else -1)

            is_b5 = 1 if bo == 5 else 0
            ov35_h, tsets_h = ((1.0 if tot_sets >= 4 else 0.0) if is_b5 else 0.0), (float(tot_sets) if is_b5 else 0.0)

            rec = h2h.get(key)
            if rec is None:
                h2h[key] = [
                    1, p1_w, p1_ss, 1.0, p1_w, p1_ss, ts, p1_w, p1_nsd,
                    is_b5, ov35_h, tsets_h, r1_1 * is_b5, r1_2 * is_b5, r2_1 * is_b5, r2_2 * is_b5,
                ]
            else:
                gap_d = min(max(0.0, (ts - rec[6]) / 86400.0), 365.0)
                dec = math.exp(-gap_d / H2H_HALF_LIFE_DAYS)
                rec[0] += 1; rec[1] += p1_w; rec[2] += p1_ss
                rec[3] = rec[3] * dec + 1.0; rec[4] = rec[4] * dec + p1_w; rec[5] = rec[5] * dec + p1_ss
                rec[6] = ts; rec[7] = p1_w; rec[8] = p1_nsd
                if is_b5:
                    rec[9] += 1; rec[10] += ov35_h; rec[11] += tsets_h
                    rec[12] += r1_1; rec[13] += r1_2; rec[14] += r2_1; rec[15] += r2_2

        i = j

    meta_cols = [c for c in ["MatchID", "Timestamp", "Date", "League", "LeagueGroup", "BestOf", "HomeTeam", "AwayTeam", "HomeSets", "AwaySets", "TotalPts"] if c in raw.columns]
    meta_df = raw.loc[valid_mask, meta_cols].reset_index(drop=True)
    feat_df = pd.DataFrame(feats[valid_mask], columns=TT_FEATURES_V22)
    out = pd.concat([meta_df, feat_df], axis=1).replace([np.inf, -np.inf], np.nan)
    for c in TT_FEATURES_V22:
        out[c] = out[c].fillna(0.0).astype(np.float32)
    for c in CATEGORICAL_FEATURES:
        out[c] = out[c].fillna("UNKNOWN").astype(str)
    return out