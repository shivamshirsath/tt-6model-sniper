import math
import os
from collections import deque
import numpy as np
import pandas as pd


TT_FEATURES_V3 = [
    # Match & League Context (4)
    "is_bo7", "league_log_matches", "league_avg_pps", "league_avg_elo_gap",
    # Multi-Horizon Elo, Glicko Z-Scores & League Elo (21)
    "h_elo_slow", "a_elo_slow", "elo_slow_diff", "elo_slow_prob", "elo_glicko_z",
    "h_elo_fast", "a_elo_fast", "elo_fast_diff",
    "h_elo_mom", "a_elo_mom", "elo_mom_diff",
    "h_mov_elo", "a_mov_elo", "mov_elo_diff", "mov_set_prob", "mov_glicko_z",
    "h_lg_elo", "a_lg_elo", "lg_elo_diff", "lg_elo_prob", "global_vs_lg_gap",
    # Uncertainty & Experience (6)
    "h_rd", "a_rd", "rd_sum", "rd_diff",
    "h_log_games", "a_log_games",
    # Multi-Horizon Form, Acceleration & Volatility (23)
    "h_ema_wr", "a_ema_wr", "ema_wr_diff",
    "h_ema_ss", "a_ema_ss", "ema_ss_diff",
    "h_w3", "a_w3", "w3_diff",
    "h_w10", "a_w10", "w10_diff",
    "h_w20", "a_w20", "w20_diff",
    "h_form_accel", "a_form_accel",
    "h_nsd10", "a_nsd10", "nsd10_diff",
    "h_vol10", "a_vol10", "vol_sum",
    # Opponent-Adjusted Strength, Style & Decider Clutch (13)
    "h_opp10", "a_opp10", "opp10_diff",
    "h_res10", "a_res10", "res10_diff",
    "h_sweep10", "a_sweep10", "sweep10_diff",
    "h_decider10", "a_decider10",
    "h_clutch10", "a_clutch10",
    # Session Fatigue, B2B Minutes, Tilt & 7-Day Load (23)
    "h_sess_games", "a_sess_games", "sess_games_diff",
    "h_sess_sets", "a_sess_sets", "sess_sets_diff",
    "h_sess_ss", "a_sess_ss", "sess_ss_diff",
    "h_sess_elo_chg", "a_sess_elo_chg",
    "h_sess_lstreak", "a_sess_lstreak",
    "h_tilt", "a_tilt",
    "h_mins_rest", "a_mins_rest", "mins_rest_diff",
    "h_is_b2b", "a_is_b2b",
    "h_7d_games", "a_7d_games", "games_7d_diff",
    # Recency H2H, Stylistic Kryptonite & Same-Day Rematch (10)
    "h2h_log_meetings", "h2h_wr", "h2h_ss",
    "h2h_decayed_wr", "h2h_decayed_ss", "h2h_days_since",
    "h2h_elo_surprise",
    "is_rematch_today", "rematch_last_won", "rematch_last_nsd",
    # Scoring Tempo (3)
    "h_pps10", "a_pps10", "exp_pps",
]

assert len(TT_FEATURES_V3) == 103


def load_tt_dataset(data_dir: str = "data") -> pd.DataFrame:
    path = os.path.join(data_dir, "master_tt_data.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run collect_tt_data.py first.")

    df = pd.read_csv(path, low_memory=False)
    df = df.dropna(subset=["Timestamp", "HomeTeam", "AwayTeam", "HomeSets", "AwaySets"])
    df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce")
    df["HomeSets"] = pd.to_numeric(df["HomeSets"], errors="coerce")
    df["AwaySets"] = pd.to_numeric(df["AwaySets"], errors="coerce")
    df = df.dropna(subset=["Timestamp", "HomeSets", "AwaySets"])

    df["HomeTeam"] = df["HomeTeam"].astype(str).str.strip()
    df["AwayTeam"] = df["AwayTeam"].astype(str).str.strip()
    df = df[
        (df["HomeTeam"] != df["AwayTeam"])
        & (df["HomeSets"] != df["AwaySets"])
        & ((df["HomeSets"] + df["AwaySets"]) >= 3)
    ]

    inferred_bo = np.where(np.maximum(df["HomeSets"], df["AwaySets"]) >= 4, 7, 5)
    if "BestOf" not in df.columns:
        df["BestOf"] = inferred_bo
    else:
        df["BestOf"] = pd.to_numeric(df["BestOf"], errors="coerce").fillna(pd.Series(inferred_bo, index=df.index))

    if "League" not in df.columns:
        df["League"] = "UNKNOWN"
    else:
        df["League"] = df["League"].fillna("UNKNOWN").astype(str).str.strip()

    if "TotalPts" not in df.columns:
        df["TotalPts"] = 0.0
    else:
        df["TotalPts"] = pd.to_numeric(df["TotalPts"], errors="coerce").fillna(0.0)

    df = df.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)
    return df


def _fast_std(seq) -> float:
    n = len(seq)
    if n < 2:
        return 0.35
    mean = sum(seq) / n
    var = sum((x - mean) * (x - mean) for x in seq) / n
    return math.sqrt(var)


def build_tt_features_v3(
    df: pd.DataFrame,
    min_player_games: int = 8,
    session_gap_sec: int = 14400,
) -> pd.DataFrame:
    """
    O(N) single-pass zero-leakage V16 feature engine (103 features).
    Adds Glicko Z-scores, same-day rematch outcomes, decider clutch, B2B minutes, and H2H kryptonite.
    """
    n = len(df)
    ts_arr = df["Timestamp"].values.astype(np.int64)
    bo_arr = df["BestOf"].values.astype(np.int32)
    lg_arr = df["League"].values
    h_arr = df["HomeTeam"].values
    a_arr = df["AwayTeam"].values
    hs_arr = df["HomeSets"].values.astype(np.int32)
    as_arr = df["AwaySets"].values.astype(np.int32)
    pts_arr = df["TotalPts"].values.astype(np.float32)

    feats = np.zeros((n, len(TT_FEATURES_V3)), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)

    # Ratings & uncertainty
    elo_slow, elo_fast, mov_elo, lg_elo = {}, {}, {}, {}
    rd_map, games_cnt = {}, {}

    # Form & match style
    ema_wr, ema_ss = {}, {}
    last20_w = {}
    last10_nsd, last10_opp, last10_res = {}, {}, {}
    last10_sweep, last10_dec, last10_clutch, last10_pps = {}, {}, {}, {}

    # Session fatigue & workload
    last_ts = {}
    sess_games, sess_sets, sess_ss_sum, sess_elo_chg, sess_lstreak = {}, {}, {}, {}, {}
    ts_7d = {}

    # H2H: (p1, p2) -> [meetings, p1_wins, p1_ss_sum, dec_w, dec_p1_w, dec_p1_ss, last_ts, last_p1_won, last_p1_nsd]
    h2h = {}

    # League online stats
    lg_cnt, lg_pps_sum, lg_pps_cnt, lg_gap_ema = {}, {}, {}, {}

    EMA_ALPHA = 0.25
    H2H_HALF_LIFE_DAYS = 60.0
    SEVEN_DAYS_SEC = 604800
    REMATCH_WINDOW_SEC = 43200  # 12 hours (same-day tournament block)

    for i in range(n):
        h = h_arr[i]
        a = a_arr[i]
        lg = lg_arr[i]
        ts = int(ts_arr[i])
        bo = int(bo_arr[i])
        is_bo7 = 1.0 if bo == 7 else 0.0
        sets_to_win = 4.0 if bo == 7 else 3.0
        hs = int(hs_arr[i])
        as_ = int(as_arr[i])
        tot_sets = hs + as_
        tot_pts = float(pts_arr[i])

        # --- 1. READ PRE-MATCH STATE (STRICT ZERO LEAKAGE) ---
        h_g = games_cnt.get(h, 0)
        a_g = games_cnt.get(a, 0)

        h_sec_rest = max(0, ts - last_ts[h]) if h in last_ts else 172800
        a_sec_rest = max(0, ts - last_ts[a]) if a in last_ts else 172800
        h_days_rest = min(h_sec_rest / 86400.0, 60.0)
        a_days_rest = min(a_sec_rest / 86400.0, 60.0)

        h_rd_prev = rd_map.get(h, 250.0)
        a_rd_prev = rd_map.get(a, 250.0)
        h_rd = min(250.0, math.sqrt(h_rd_prev * h_rd_prev + 324.0 * h_days_rest))
        a_rd = min(250.0, math.sqrt(a_rd_prev * a_rd_prev + 324.0 * a_days_rest))
        rd_denom = math.sqrt(h_rd * h_rd + a_rd * a_rd + 1000.0)

        h_es = elo_slow.get(h, 1500.0)
        a_es = elo_slow.get(a, 1500.0)
        es_diff = h_es - a_es
        es_prob = 1.0 / (1.0 + 10.0 ** (-es_diff / 400.0))
        elo_z = es_diff / rd_denom

        h_ef = elo_fast.get(h, 1500.0)
        a_ef = elo_fast.get(a, 1500.0)
        ef_diff = h_ef - a_ef
        ef_prob = 1.0 / (1.0 + 10.0 ** (-ef_diff / 400.0))

        h_mv = mov_elo.get(h, 1500.0)
        a_mv = mov_elo.get(a, 1500.0)
        mv_diff = h_mv - a_mv
        mv_set_prob = 1.0 / (1.0 + 10.0 ** (-mv_diff / 350.0))
        mov_z = mv_diff / rd_denom

        h_le = lg_elo.get((lg, h), 1500.0)
        a_le = lg_elo.get((lg, a), 1500.0)
        le_diff = h_le - a_le
        le_prob = 1.0 / (1.0 + 10.0 ** (-le_diff / 400.0))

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

        if h_g >= min_player_games and a_g >= min_player_games:
            valid_mask[i] = True

            lc = lg_cnt.get(lg, 0)
            l_pps = (lg_pps_sum[lg] / lg_pps_cnt[lg]) if lg_pps_cnt.get(lg, 0) >= 20 else 18.5
            l_gap = lg_gap_ema.get(lg, 80.0)

            h_mom = h_ef - h_es
            a_mom = a_ef - a_es

            hw_list = list(last20_w[h])
            aw_list = list(last20_w[a])
            h_w20 = sum(hw_list) / len(hw_list)
            a_w20 = sum(aw_list) / len(aw_list)
            h_w10 = sum(hw_list[-10:]) / min(len(hw_list), 10)
            a_w10 = sum(aw_list[-10:]) / min(len(aw_list), 10)
            h_w3 = sum(hw_list[-3:]) / min(len(hw_list), 3)
            a_w3 = sum(aw_list[-3:]) / min(len(aw_list), 3)

            hnsd_q = last10_nsd[h]
            ansd_q = last10_nsd[a]
            h_nsd10 = sum(hnsd_q) / len(hnsd_q)
            a_nsd10 = sum(ansd_q) / len(ansd_q)
            h_vol10 = _fast_std(hnsd_q)
            a_vol10 = _fast_std(ansd_q)

            h_opp10 = sum(last10_opp[h]) / len(last10_opp[h])
            a_opp10 = sum(last10_opp[a]) / len(last10_opp[a])
            h_res10 = sum(last10_res[h]) / len(last10_res[h])
            a_res10 = sum(last10_res[a]) / len(last10_res[a])

            h_sw10 = sum(last10_sweep[h]) / len(last10_sweep[h])
            a_sw10 = sum(last10_sweep[a]) / len(last10_sweep[a])
            h_dec10 = sum(last10_dec[h]) / len(last10_dec[h])
            a_dec10 = sum(last10_dec[a]) / len(last10_dec[a])

            hcl_q = last10_clutch[h]
            acl_q = last10_clutch[a]
            h_cl10 = (sum(hcl_q) / len(hcl_q)) if len(hcl_q) >= 2 else 0.5
            a_cl10 = (sum(acl_q) / len(acl_q)) if len(acl_q) >= 2 else 0.5

            hpps_q = last10_pps[h]
            apps_q = last10_pps[a]
            h_pps10 = (sum(hpps_q) / len(hpps_q)) if hpps_q else l_pps
            a_pps10 = (sum(apps_q) / len(apps_q)) if apps_q else l_pps

            h_ewr = ema_wr.get(h, 0.5)
            a_ewr = ema_wr.get(a, 0.5)
            h_ess = ema_ss.get(h, 0.5)
            a_ess = ema_ss.get(a, 0.5)

            if h in last_ts and h_sec_rest < session_gap_sec:
                h_sg = sess_games[h]
                h_ssets = sess_sets[h]
                h_sss = sess_ss_sum[h] / h_sg if h_sg > 0 else 0.5
                h_sechg = sess_elo_chg[h]
                h_sls = sess_lstreak[h]
            else:
                h_sg, h_ssets, h_sss, h_sechg, h_sls = 0, 0, 0.5, 0.0, 0

            if a in last_ts and a_sec_rest < session_gap_sec:
                a_sg = sess_games[a]
                a_ssets = sess_sets[a]
                a_sss = sess_ss_sum[a] / a_sg if a_sg > 0 else 0.5
                a_sechg = sess_elo_chg[a]
                a_sls = sess_lstreak[a]
            else:
                a_sg, a_ssets, a_sss, a_sechg, a_sls = 0, 0, 0.5, 0.0, 0

            h_tilt = 1.0 if (h_sg >= 2 and h_sls >= 2) else 0.0
            a_tilt = 1.0 if (a_sg >= 2 and a_sls >= 2) else 0.0
            h_mins = min(h_sec_rest / 60.0, 1440.0)
            a_mins = min(a_sec_rest / 60.0, 1440.0)
            h_b2b = 1.0 if h_sec_rest <= 2400 else 0.0
            a_b2b = 1.0 if a_sec_rest <= 2400 else 0.0

            # H2H + Stylistic Kryptonite + Same-Day Rematch
            if h < a:
                rec = h2h.get((h, a))
                if rec:
                    hm = rec[0]
                    h2h_wr = (rec[1] + 1.0) / (hm + 2.0)
                    h2h_ss = (rec[2] + 1.0) / (hm + 2.0)
                    gap_sec = max(0, ts - rec[6])
                    gap_d = min(gap_sec / 86400.0, 365.0)
                    dec = math.exp(-gap_d / H2H_HALF_LIFE_DAYS)
                    ew = rec[3] * dec
                    h2h_dwr = (rec[4] * dec + 0.5) / (ew + 1.0)
                    h2h_dss = (rec[5] * dec + 0.5) / (ew + 1.0)
                    if 0 < gap_sec <= REMATCH_WINDOW_SEC:
                        is_rematch = 1.0
                        rem_won = 1.0 if rec[7] > 0.5 else -1.0
                        rem_nsd = rec[8]
                    else:
                        is_rematch, rem_won, rem_nsd = 0.0, 0.0, 0.0
                else:
                    hm, h2h_wr, h2h_ss, h2h_dwr, h2h_dss, gap_d = 0, 0.5, 0.5, 0.5, 0.5, 365.0
                    is_rematch, rem_won, rem_nsd = 0.0, 0.0, 0.0
            else:
                rec = h2h.get((a, h))
                if rec:
                    hm = rec[0]
                    h2h_wr = 1.0 - ((rec[1] + 1.0) / (hm + 2.0))
                    h2h_ss = 1.0 - ((rec[2] + 1.0) / (hm + 2.0))
                    gap_sec = max(0, ts - rec[6])
                    gap_d = min(gap_sec / 86400.0, 365.0)
                    dec = math.exp(-gap_d / H2H_HALF_LIFE_DAYS)
                    ew = rec[3] * dec
                    h2h_dwr = 1.0 - ((rec[4] * dec + 0.5) / (ew + 1.0))
                    h2h_dss = 1.0 - ((rec[5] * dec + 0.5) / (ew + 1.0))
                    if 0 < gap_sec <= REMATCH_WINDOW_SEC:
                        is_rematch = 1.0
                        rem_won = -1.0 if rec[7] > 0.5 else 1.0
                        rem_nsd = -rec[8]
                    else:
                        is_rematch, rem_won, rem_nsd = 0.0, 0.0, 0.0
                else:
                    hm, h2h_wr, h2h_ss, h2h_dwr, h2h_dss, gap_d = 0, 0.5, 0.5, 0.5, 0.5, 365.0
                    is_rematch, rem_won, rem_nsd = 0.0, 0.0, 0.0

            h2h_surp = (h2h_dwr - es_prob) * min(hm / 5.0, 1.0)

            feats[i] = (
                # Context (4)
                is_bo7, math.log1p(lc), l_pps, l_gap,
                # Elo & Glicko Z (21)
                h_es, a_es, es_diff, es_prob, elo_z,
                h_ef, a_ef, ef_diff,
                h_mom, a_mom, h_mom - a_mom,
                h_mv, a_mv, mv_diff, mv_set_prob, mov_z,
                h_le, a_le, le_diff, le_prob, es_diff - le_diff,
                # RD & Experience (6)
                h_rd, a_rd, h_rd + a_rd, h_rd - a_rd,
                math.log1p(h_g), math.log1p(a_g),
                # Form & Volatility (23)
                h_ewr, a_ewr, h_ewr - a_ewr,
                h_ess, a_ess, h_ess - a_ess,
                h_w3, a_w3, h_w3 - a_w3,
                h_w10, a_w10, h_w10 - a_w10,
                h_w20, a_w20, h_w20 - a_w20,
                h_w3 - h_w20, a_w3 - a_w20,
                h_nsd10, a_nsd10, h_nsd10 - a_nsd10,
                h_vol10, a_vol10, h_vol10 + a_vol10,
                # Opp-Adjusted & Style (13)
                h_opp10, a_opp10, h_opp10 - a_opp10,
                h_res10, a_res10, h_res10 - a_res10,
                h_sw10, a_sw10, h_sw10 - a_sw10,
                h_dec10, a_dec10,
                h_cl10, a_cl10,
                # Session Fatigue, B2B & 7D (23)
                h_sg, a_sg, h_sg - a_sg,
                h_ssets, a_ssets, h_ssets - a_ssets,
                h_sss, a_sss, h_sss - a_sss,
                h_sechg, a_sechg,
                h_sls, a_sls,
                h_tilt, a_tilt,
                h_mins, a_mins, h_mins - a_mins,
                h_b2b, a_b2b,
                h_7d, a_7d, h_7d - a_7d,
                # H2H & Rematch (10)
                math.log1p(hm), h2h_wr, h2h_ss,
                h2h_dwr, h2h_dss, gap_d,
                h2h_surp,
                is_rematch, rem_won, rem_nsd,
                # Tempo (3)
                h_pps10, a_pps10, 0.5 * (h_pps10 + a_pps10),
            )

        # --- 2. UPDATE STATE WITH ACTUAL OUTCOME ---
        h_won = 1.0 if hs > as_ else 0.0
        h_ss = hs / tot_sets
        a_ss = 1.0 - h_ss
        norm_sd = (hs - as_) / sets_to_win
        h_sweep = 1.0 if (hs > as_ and as_ == 0) else 0.0
        a_sweep = 1.0 if (as_ > hs and hs == 0) else 0.0
        is_decider = 1.0 if (tot_sets == (7 if bo == 7 else 5)) else 0.0
        set_res = h_ss - mv_set_prob

        k_slow_h = 10.0 + 14.0 * (h_rd / 250.0)
        k_slow_a = 10.0 + 14.0 * (a_rd / 250.0)
        k_mov_h = 20.0 + 24.0 * (h_rd / 250.0)
        k_mov_a = 20.0 + 24.0 * (a_rd / 250.0)

        delta_slow_h = k_slow_h * (h_won - es_prob)
        delta_slow_a = -k_slow_a * (h_won - es_prob)
        elo_slow[h] = h_es + delta_slow_h
        elo_slow[a] = a_es + delta_slow_a

        delta_fast = 40.0 * (h_won - ef_prob)
        elo_fast[h] = h_ef + delta_fast
        elo_fast[a] = a_ef - delta_fast

        mov_elo[h] = h_mv + k_mov_h * set_res
        mov_elo[a] = a_mv - k_mov_a * set_res

        delta_lg = 24.0 * (h_won - le_prob)
        lg_elo[(lg, h)] = h_le + delta_lg
        lg_elo[(lg, a)] = a_le - delta_lg

        rd_map[h] = max(35.0, h_rd * 0.94)
        rd_map[a] = max(35.0, a_rd * 0.94)
        games_cnt[h] = h_g + 1
        games_cnt[a] = a_g + 1

        ema_wr[h] = (1.0 - EMA_ALPHA) * ema_wr.get(h, 0.5) + EMA_ALPHA * h_won
        ema_wr[a] = (1.0 - EMA_ALPHA) * ema_wr.get(a, 0.5) + EMA_ALPHA * (1.0 - h_won)
        ema_ss[h] = (1.0 - EMA_ALPHA) * ema_ss.get(h, 0.5) + EMA_ALPHA * h_ss
        ema_ss[a] = (1.0 - EMA_ALPHA) * ema_ss.get(a, 0.5) + EMA_ALPHA * a_ss

        for p in (h, a):
            if p not in last20_w:
                last20_w[p] = deque(maxlen=20)
                last10_nsd[p] = deque(maxlen=10)
                last10_opp[p] = deque(maxlen=10)
                last10_res[p] = deque(maxlen=10)
                last10_sweep[p] = deque(maxlen=10)
                last10_dec[p] = deque(maxlen=10)
                last10_clutch[p] = deque(maxlen=10)
                last10_pps[p] = deque(maxlen=10)
                ts_7d[p] = deque()

        last20_w[h].append(h_won)
        last20_w[a].append(1.0 - h_won)
        last10_nsd[h].append(norm_sd)
        last10_nsd[a].append(-norm_sd)
        last10_opp[h].append(a_es)
        last10_opp[a].append(h_es)
        last10_res[h].append(set_res)
        last10_res[a].append(-set_res)
        last10_sweep[h].append(h_sweep)
        last10_sweep[a].append(a_sweep)
        last10_dec[h].append(is_decider)
        last10_dec[a].append(is_decider)
        if is_decider > 0.5:
            last10_clutch[h].append(h_won)
            last10_clutch[a].append(1.0 - h_won)

        if tot_pts > 20.0:
            pps = tot_pts / tot_sets
            last10_pps[h].append(pps)
            last10_pps[a].append(pps)
            lg_pps_sum[lg] = lg_pps_sum.get(lg, 0.0) + pps
            lg_pps_cnt[lg] = lg_pps_cnt.get(lg, 0) + 1
        lg_cnt[lg] = lg_cnt.get(lg, 0) + 1
        lg_gap_ema[lg] = 0.98 * lg_gap_ema.get(lg, 80.0) + 0.02 * abs(es_diff)

        for p, won_p, ss_p, echg_p, sec_gap in (
            (h, h_won, h_ss, delta_slow_h, h_sec_rest),
            (a, 1.0 - h_won, a_ss, delta_slow_a, a_sec_rest),
        ):
            if p not in last_ts or sec_gap >= session_gap_sec:
                sess_games[p] = 1
                sess_sets[p] = tot_sets
                sess_ss_sum[p] = ss_p
                sess_elo_chg[p] = echg_p
                sess_lstreak[p] = 0 if won_p > 0.5 else 1
            else:
                sess_games[p] += 1
                sess_sets[p] += tot_sets
                sess_ss_sum[p] += ss_p
                sess_elo_chg[p] += echg_p
                sess_lstreak[p] = 0 if won_p > 0.5 else (sess_lstreak[p] + 1)
            last_ts[p] = ts
            ts_7d[p].append(ts)

        if h < a:
            key = (h, a)
            p1_w, p1_ss, p1_nsd = h_won, h_ss, norm_sd
        else:
            key = (a, h)
            p1_w, p1_ss, p1_nsd = 1.0 - h_won, a_ss, -norm_sd

        if key not in h2h:
            h2h[key] = [1, p1_w, p1_ss, 1.0, p1_w, p1_ss, ts, p1_w, p1_nsd]
        else:
            rec = h2h[key]
            gap_d = min(max(0.0, (ts - rec[6]) / 86400.0), 365.0)
            dec = math.exp(-gap_d / H2H_HALF_LIFE_DAYS)
            rec[0] += 1
            rec[1] += p1_w
            rec[2] += p1_ss
            rec[3] = rec[3] * dec + 1.0
            rec[4] = rec[4] * dec + p1_w
            rec[5] = rec[5] * dec + p1_ss
            rec[6] = ts
            rec[7] = p1_w
            rec[8] = p1_nsd

    core_meta = ["MatchID", "Timestamp", "Date", "League", "BestOf", "HomeTeam", "AwayTeam", "HomeSets", "AwaySets", "TotalPts"]
    odds_like = [c for c in df.columns if any(k in c.lower() for k in ("odd", "b365", "pinn", "price", "ml_", "line")) and c not in core_meta]
    keep_meta = [c for c in core_meta if c in df.columns] + odds_like

    feat_df = pd.DataFrame(feats[valid_mask], columns=TT_FEATURES_V3)
    meta_df = df.loc[valid_mask, keep_meta].reset_index(drop=True)
    return pd.concat([meta_df, feat_df], axis=1)