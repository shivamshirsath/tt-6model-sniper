"""
V23 Apex Feature Engine (329 Numeric + 2 Categorical + 8x8 Siamese Sequence Tensors).
Extends V22 with:
- Online Multidimensional Elo (mElo, rank-4 skew-symmetric non-transitive style matchups)
- Same-Day Pod / Round-Robin Transitive Graph (4-hour common-opponent triangles)
- Inter-Engine Disagreement & Consensus (std/range across 8 orthogonal rating engines)
- Step-Up-in-Class, Pod Dead-Rubber Index, and Within-Match Set Volatility
- CPU-Friendly (N, 2, 8, 8) Siamese Match-History Sequence Tensors (exact Home <-> Away swap)
"""
from __future__ import annotations

import math
import os
from collections import deque

import numpy as np
import pandas as pd

from features_tt_v22 import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    SCORELINE_TO_IDX,
    TT_FEATURES_V22,
    build_tt_features_v22,
    league_group,
    load_banned_leagues,
    load_tt_dataset,
    mirror_features_v22,
)

SEQ_LEN = 8
SEQ_DIM = 8

# 1. V23 Symmetric additions (8)
V23_SYM = [
    "melo_abs_style_edge",
    "melo_abs_diff",
    "pod_co_cnt",
    "rating_prob_std",
    "rating_prob_rng",
    "max_step_up",
    "sum_dead_rubber",
    "set_vol_sum",
]

# 2. V23 Paired additions (6 pairs = 12)
V23_PAIR = [
    ("h_melo_r", "a_melo_r"),
    ("h_melo_norm", "a_melo_norm"),
    ("h_pod_co_ss", "a_pod_co_ss"),
    ("h_step_up", "a_step_up"),
    ("h_dead_rubber", "a_dead_rubber"),
    ("h_set_vol", "a_set_vol"),
]

# 3. V23 Anti-symmetric signed additions (6)
V23_NEG = [
    "melo_r_diff",
    "melo_style_edge",
    "melo_total_logit",
    "pod_co_edge",
    "step_up_diff",
    "melo_vs_elo_gap",
]

# 4. V23 Complement probability additions (2)
V23_COMP = [
    "melo_prob",
    "rating_prob_mean",
]

V23_ADDON_FEATURES = (
    V23_SYM
    + [c for pair in V23_PAIR for c in pair]
    + V23_NEG
    + V23_COMP
)
TT_FEATURES_V23 = TT_FEATURES_V22 + V23_ADDON_FEATURES
assert len(V23_ADDON_FEATURES) == 28
assert len(TT_FEATURES_V23) == 329

_V23_COL_TO_IDX = {c: i for i, c in enumerate(V23_ADDON_FEATURES)}
_V23_PAIR_H = np.array([_V23_COL_TO_IDX[h] for h, _ in V23_PAIR], dtype=np.int64)
_V23_PAIR_A = np.array([_V23_COL_TO_IDX[a] for _, a in V23_PAIR], dtype=np.int64)
_V23_NEG = np.array([_V23_COL_TO_IDX[c] for c in V23_NEG], dtype=np.int64)
_V23_COMP = np.array([_V23_COL_TO_IDX[c] for c in V23_COMP], dtype=np.int64)


def mirror_features_v23(X_num: np.ndarray) -> np.ndarray:
    """Exact O(N) Home <-> Away symmetry mirror for all 329 V23 features."""
    Xm = np.empty_like(X_num)
    Xm[:, :301] = mirror_features_v22(X_num[:, :301])
    add = X_num[:, 301:]
    add_m = add.copy()
    add_m[:, _V23_PAIR_H] = add[:, _V23_PAIR_A]
    add_m[:, _V23_PAIR_A] = add[:, _V23_PAIR_H]
    add_m[:, _V23_NEG] = -add[:, _V23_NEG]
    add_m[:, _V23_COMP] = 1.0 - add[:, _V23_COMP]
    Xm[:, 301:] = add_m
    return Xm


def mirror_sequences_v23(seqs: np.ndarray) -> np.ndarray:
    """Exact Home <-> Away mirror for (N, 2, SEQ_LEN, SEQ_DIM) sequence tensors."""
    return seqs[:, [1, 0], :, :].copy()


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 20.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -20.0))
    return z / (1.0 + z)


def build_tt_features_v23(
    raw: pd.DataFrame,
    min_player_games: int = 8,
    session_gap_sec: int = 14400,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Returns:
      - full_df: DataFrame with metadata + 329 V23 numeric features + 2 categorical features
      - seqs: float32 array of shape (len(full_df), 2, 8, 8) for Siamese Sequence DL
    """
    raw = raw.copy()
    if "LeagueGroup" not in raw.columns:
        raw["LeagueGroup"] = raw["League"].map(league_group)
    raw = raw.sort_values(["Timestamp", "MatchID"], kind="mergesort").reset_index(drop=True)

    # 1. Exact V22 baseline features
    v22_df = build_tt_features_v22(raw, min_player_games=min_player_games, session_gap_sec=session_gap_sec)

    # 2. Fast O(N) V23 addon + sequence tensor pass
    n = len(raw)
    ts_arr = raw["Timestamp"].values.astype(np.int64)
    bo_arr = raw["BestOf"].values.astype(np.int32)
    lg_arr = raw["League"].values
    h_arr = raw["HomeTeam"].values
    a_arr = raw["AwayTeam"].values
    hs_arr = raw["HomeSets"].values.astype(np.int32)
    as_arr = raw["AwaySets"].values.astype(np.int32)
    pts_arr = raw["TotalPts"].values.astype(np.float32)

    addon = np.zeros((n, len(V23_ADDON_FEATURES)), dtype=np.float32)
    seqs = np.zeros((n, 2, SEQ_LEN, SEQ_DIM), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)

    games_cnt = {}
    elo_ref = {}
    last_ts = {}
    sess_games, sess_wins = {}, {}
    last10_opp = {}
    lg_pps_sum, lg_pps_cnt = {}, {}

    # Online mElo (scalar r + 4D style vector u = [u0, u1, u2, u3])
    # Skew-symmetric bilinear form: u_h^T S u_a = (u0*v1 - u1*v0) + (u2*v3 - u3*v2)
    melo_r = {}
    melo_u = {}

    # Same-day pod opponents: player -> deque of (ts, opp, set_share)
    pod_opps = {}
    # Within-match set volatility EMA
    set_vol = {}
    # Sequence history: player -> deque of (ts, opp_elo_diff, won, ss, nsd, close_c, is_dec)
    seq_hist = {}

    i = 0
    valid_idx = 0
    # Pull V22 probability columns for inter-engine disagreement
    v22_probs = v22_df[
        ["elo_slow_prob", "mov_set_prob", "set_elo_prob", "pt_elo_prob", "bt_win_prob", "ts_win_prob", "kalman_win_prob"]
    ].values

    while i < n:
        ts = int(ts_arr[i])
        j = i + 1
        while j < n and ts_arr[j] == ts:
            j += 1

        batch_pre = []
        for k in range(i, j):
            h, a, lg = h_arr[k], a_arr[k], lg_arr[k]
            h_g, a_g = games_cnt.get(h, 0), games_cnt.get(a, 0)

            h_mr, a_mr = melo_r.get(h, 0.0), melo_r.get(a, 0.0)
            hu = melo_u.get(h, (0.0, 0.0, 0.0, 0.0))
            au = melo_u.get(a, (0.0, 0.0, 0.0, 0.0))
            style_edge = (hu[0] * au[1] - hu[1] * au[0]) + (hu[2] * au[3] - hu[3] * au[2])
            mr_diff = h_mr - a_mr
            m_logit = mr_diff + style_edge
            m_prob = _sigmoid(m_logit)

            h_er, a_er = elo_ref.get(h, 1500.0), elo_ref.get(a, 1500.0)
            es_prob = 1.0 / (1.0 + 10.0 ** (-(h_er - a_er) / 400.0))

            h_sec = max(0, ts - last_ts[h]) if h in last_ts else 172800
            a_sec = max(0, ts - last_ts[a]) if a in last_ts else 172800

            batch_pre.append((h_mr, a_mr, hu, au, m_prob, h_er, a_er, es_prob, h_sec, a_sec))

            if h_g < min_player_games or a_g < min_player_games:
                continue
            valid_mask[k] = True

            h_unorm = math.sqrt(hu[0] * hu[0] + hu[1] * hu[1] + hu[2] * hu[2] + hu[3] * hu[3])
            a_unorm = math.sqrt(au[0] * au[0] + au[1] * au[1] + au[2] * au[2] + au[3] * au[3])

            # Same-day pod common opponents (within session_gap_sec = 4h)
            hp_q = pod_opps.get(h)
            ap_q = pod_opps.get(a)
            if hp_q and ap_q:
                h_map = {opp: ss for t0, opp, ss in hp_q if (ts - t0) <= session_gap_sec}
                a_map = {opp: ss for t0, opp, ss in ap_q if (ts - t0) <= session_gap_sec}
                shared = h_map.keys() & a_map.keys()
                p_cnt = len(shared)
                if p_cnt > 0:
                    h_pco = sum(h_map[o] for o in shared) / p_cnt
                    a_pco = sum(a_map[o] for o in shared) / p_cnt
                    p_edge = (h_pco - a_pco) * min(p_cnt / 2.0, 1.0)
                else:
                    h_pco, a_pco, p_edge = 0.5, 0.5, 0.0
            else:
                p_cnt, h_pco, a_pco, p_edge = 0, 0.5, 0.5, 0.0

            # Step-up in class (current opponent Elo vs player's recent 10-match avg opponent Elo)
            h_avg_opp = (sum(last10_opp[h]) / len(last10_opp[h])) if h in last10_opp and last10_opp[h] else 1500.0
            a_avg_opp = (sum(last10_opp[a]) / len(last10_opp[a])) if a in last10_opp and last10_opp[a] else 1500.0
            h_step = (a_er - h_avg_opp) / 400.0
            a_step = (h_er - a_avg_opp) / 400.0

            # Pod dead-rubber flag (0-2 or worse in current session)
            h_dr = 1.0 if (h in last_ts and h_sec < session_gap_sec and sess_games[h] >= 2 and sess_wins[h] == 0) else 0.0
            a_dr = 1.0 if (a in last_ts and a_sec < session_gap_sec and sess_games[a] >= 2 and sess_wins[a] == 0) else 0.0

            h_sv = set_vol.get(h, 0.30)
            a_sv = set_vol.get(a, 0.30)

            # Inter-engine disagreement across 8 orthogonal rating models
            p7 = v22_probs[valid_idx]
            p8 = (p7[0], p7[1], p7[2], p7[3], p7[4], p7[5], p7[6], m_prob)
            p_mean = sum(p8) / 8.0
            p_std = math.sqrt(sum((x - p_mean) * (x - p_mean) for x in p8) / 8.0)
            p_rng = max(p8) - min(p8)

            addon[k] = (
                # SYM (8)
                abs(style_edge), abs(mr_diff), math.log1p(p_cnt),
                p_std, p_rng, max(h_step, a_step), h_dr + a_dr, h_sv + a_sv,
                # PAIR (12)
                h_mr, a_mr, h_unorm, a_unorm, h_pco, a_pco,
                h_step, a_step, h_dr, a_dr, h_sv, a_sv,
                # NEG (6)
                mr_diff, style_edge, m_logit, p_edge, h_step - a_step, m_prob - es_prob,
                # COMP (2)
                m_prob, p_mean,
            )

            # Populate Siamese Sequence Tensors (last 8 matches for Home and Away)
            for side, p in ((0, h), (1, a)):
                hq = seq_hist.get(p)
                if hq:
                    offset = SEQ_LEN - len(hq)
                    for idx_s, rec in enumerate(hq):
                        t0, o_diff, w_v, ss_v, nsd_v, cl_c, dec_v = rec
                        hrs_ago = max(0.0, (ts - t0) / 3600.0)
                        same_sess = 1.0 if (ts - t0) <= session_gap_sec else 0.0
                        seqs[k, side, offset + idx_s] = (
                            o_diff, w_v, ss_v, nsd_v, cl_c,
                            min(math.log1p(hrs_ago) / 6.0, 2.0), same_sess, dec_v,
                        )
            valid_idx += 1

        # --- BATCH STATE UPDATE ---
        for b_idx, k in enumerate(range(i, j)):
            h, a, lg = h_arr[k], a_arr[k], lg_arr[k]
            bo = int(bo_arr[k])
            hs, as_ = int(hs_arr[k]), int(as_arr[k])
            tot_sets = hs + as_
            tot_pts = float(pts_arr[k])
            sets_to_win = 4.0 if bo == 7 else 3.0

            h_mr, a_mr, hu, au, m_prob, h_er, a_er, es_prob, h_sec, a_sec = batch_pre[b_idx]

            h_won = 1.0 if hs > as_ else 0.0
            h_ss, a_ss = hs / tot_sets, as_ / tot_sets
            norm_sd = (hs - as_) / sets_to_win
            is_dec = 1.0 if (tot_sets == (7 if bo == 7 else 5)) else 0.0
            is_sweep_match = 1.0 if (hs == 0 or as_ == 0) else 0.0

            # Online mElo gradient update (set-share target + L2 decay on style vectors)
            err = h_ss - m_prob
            lr_r = 0.09
            lr_u = 0.055
            decay_u = 0.996
            melo_r[h] = max(-6.0, min(6.0, h_mr + lr_r * err))
            melo_r[a] = max(-6.0, min(6.0, a_mr - lr_r * err))

            # d(style_edge)/d(hu) = (au[1], -au[0], au[3], -au[2])
            # d(style_edge)/d(au) = (-hu[1], hu[0], -hu[3], hu[2])
            # Small deterministic symmetry-breaking seed if both vectors are near zero
            if hu == (0.0, 0.0, 0.0, 0.0):
                hv = (hash(h) % 997) / 997.0 * 0.08 - 0.04
                hu = (hv, -hv, hv * 0.5, hv * 0.5)
            if au == (0.0, 0.0, 0.0, 0.0):
                av = (hash(a) % 997) / 997.0 * 0.08 - 0.04
                au = (av, -av, av * 0.5, av * 0.5)

            melo_u[h] = (
                max(-2.5, min(2.5, hu[0] * decay_u + lr_u * err * au[1])),
                max(-2.5, min(2.5, hu[1] * decay_u - lr_u * err * au[0])),
                max(-2.5, min(2.5, hu[2] * decay_u + lr_u * err * au[3])),
                max(-2.5, min(2.5, hu[3] * decay_u - lr_u * err * au[2])),
            )
            melo_u[a] = (
                max(-2.5, min(2.5, au[0] * decay_u - lr_u * err * hu[1])),
                max(-2.5, min(2.5, au[1] * decay_u + lr_u * err * hu[0])),
                max(-2.5, min(2.5, au[2] * decay_u - lr_u * err * hu[3])),
                max(-2.5, min(2.5, au[3] * decay_u + lr_u * err * hu[2])),
            )

            # Reference Elo + PPS closeness
            elo_ref[h] = h_er + 18.0 * (h_won - es_prob)
            elo_ref[a] = a_er - 18.0 * (h_won - es_prob)

            l_pps = (lg_pps_sum[lg] / lg_pps_cnt[lg]) if lg_pps_cnt.get(lg, 0) >= 20 else 18.5
            if tot_pts > 20.0:
                pps = tot_pts / tot_sets
                close_c = max(-0.35, min(0.45, (pps / max(l_pps, 12.0)) - 1.0))
                lg_pps_sum[lg] = lg_pps_sum.get(lg, 0.0) + pps
                lg_pps_cnt[lg] = lg_pps_cnt.get(lg, 0) + 1
            else:
                close_c = 0.0

            set_vol[h] = 0.90 * set_vol.get(h, 0.30) + 0.10 * is_sweep_match
            set_vol[a] = 0.90 * set_vol.get(a, 0.30) + 0.10 * is_sweep_match

            for p, opp, won_p, ss_p, nsd_p, sec_gap, self_e, opp_e in (
                (h, a, h_won, h_ss, norm_sd, h_sec, h_er, a_er),
                (a, h, 1.0 - h_won, a_ss, -norm_sd, a_sec, a_er, h_er),
            ):
                games_cnt[p] = games_cnt.get(p, 0) + 1
                if p not in last_ts or sec_gap >= session_gap_sec:
                    sess_games[p] = 1
                    sess_wins[p] = 1 if won_p > 0.5 else 0
                else:
                    sess_games[p] += 1
                    sess_wins[p] += 1 if won_p > 0.5 else 0
                last_ts[p] = ts

                if p not in last10_opp:
                    last10_opp[p] = deque(maxlen=10)
                    pod_opps[p] = deque(maxlen=12)
                    seq_hist[p] = deque(maxlen=SEQ_LEN)
                last10_opp[p].append(opp_e)
                pod_opps[p].append((ts, opp, ss_p))
                seq_hist[p].append((ts, (opp_e - self_e) / 400.0, won_p, ss_p, nsd_p, close_c, is_dec))

        i = j

    assert valid_idx == len(v22_df), f"Alignment mismatch: {valid_idx} vs {len(v22_df)}"
    addon_df = pd.DataFrame(addon[valid_mask], columns=V23_ADDON_FEATURES).replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    full_df = pd.concat([v22_df.reset_index(drop=True), addon_df.reset_index(drop=True)], axis=1)
    seqs_out = np.nan_to_num(seqs[valid_mask], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return full_df, seqs_out