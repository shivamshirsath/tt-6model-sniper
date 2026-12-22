import os
from collections import deque
import numpy as np
import pandas as pd


TT_FEATURES = [
    "is_bo7",
    "h_elo", "a_elo", "elo_diff", "elo_win_prob",
    "h_games", "a_games",
    "h_win10", "a_win10", "win10_diff",
    "h_setdiff10", "a_setdiff10", "setdiff10_diff",
    "h_vol10", "a_vol10",
    "h_today_games", "a_today_games", "today_games_diff",
    "h_today_win_rate", "a_today_win_rate", "today_wr_diff",
    "h_today_set_diff", "a_today_set_diff", "today_sd_diff",
    "h_loss_streak", "a_loss_streak",
    "h_hrs_rest", "a_hrs_rest", "rest_diff",
    "h2h_meetings", "h2h_h_win_rate", "h2h_h_set_diff",
    "h_avg_pts10", "a_avg_pts10", "exp_pts_sum",
]


def load_tt_dataset(data_dir: str = "data") -> pd.DataFrame:
    path = os.path.join(data_dir, "master_tt_data.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run collect_tt_data.py first.")
    df = pd.read_csv(path, low_memory=False)
    df = df.dropna(subset=["Timestamp", "HomeTeam", "AwayTeam", "HomeSets", "AwaySets"])
    df = df.sort_values("Timestamp").reset_index(drop=True)
    return df


def build_tt_features(df: pd.DataFrame, min_player_games: int = 5) -> pd.DataFrame:
    """
    Fast single-pass zero-leakage feature builder for 500k+ Table Tennis matches.
    Computes Elo, Intraday Form/Fatigue, H2H, and Last-10 rolling stats strictly BEFORE each match.
    """
    n = len(df)
    ts_arr = df["Timestamp"].values.astype(np.int64)
    day_arr = (ts_arr // 86400).astype(np.int64)
    bo_arr = df["BestOf"].values.astype(np.int32)
    h_arr = df["HomeTeam"].astype(str).values
    a_arr = df["AwayTeam"].astype(str).values
    hs_arr = df["HomeSets"].values.astype(np.int32)
    as_arr = df["AwaySets"].values.astype(np.int32)
    pts_arr = df["TotalPts"].fillna(0).values.astype(np.float32)

    # Pre-allocate output matrix
    feats = np.zeros((n, len(TT_FEATURES)), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)

    elo = {}
    games_cnt = {}
    last10_w = {}
    last10_sd = {}
    last10_pts = {}
    last_ts = {}
    last_day = {}
    td_games = {}
    td_wins = {}
    td_sd = {}
    td_lstreak = {}
    h2h = {}  # (p1, p2) -> [meetings, p1_wins, p1_set_diff]

    K = 24.0

    for i in range(n):
        h = h_arr[i]
        a = a_arr[i]
        ts = int(ts_arr[i])
        day = int(day_arr[i])
        hs = int(hs_arr[i])
        as_ = int(as_arr[i])
        tot_pts = float(pts_arr[i])

        # --- 1. READ PRE-MATCH STATE (ZERO LEAKAGE) ---
        h_e = elo.get(h, 1500.0)
        a_e = elo.get(a, 1500.0)
        e_diff = h_e - a_e
        e_prob = 1.0 / (1.0 + 10.0 ** (-e_diff / 400.0))

        h_g = games_cnt.get(h, 0)
        a_g = games_cnt.get(a, 0)

        if h_g >= min_player_games and a_g >= min_player_games:
            valid_mask[i] = True

            hw_q = last10_w[h]
            aw_q = last10_w[a]
            hsd_q = last10_sd[h]
            asd_q = last10_sd[a]
            hp_q = last10_pts[h]
            ap_q = last10_pts[a]

            h_w10 = sum(hw_q) / len(hw_q)
            a_w10 = sum(aw_q) / len(aw_q)
            h_sd10 = sum(hsd_q) / len(hsd_q)
            a_sd10 = sum(asd_q) / len(asd_q)
            h_vol = float(np.std(hsd_q)) if len(hsd_q) >= 2 else 2.0
            a_vol = float(np.std(asd_q)) if len(asd_q) >= 2 else 2.0
            h_p10 = sum(hp_q) / len(hp_q) if hp_q else 72.0
            a_p10 = sum(ap_q) / len(ap_q) if ap_q else 72.0

            # Intraday stats (reset if new day)
            if last_day.get(h, -1) == day:
                h_tg = td_games[h]
                h_twr = td_wins[h] / h_tg if h_tg > 0 else 0.5
                h_tsd = td_sd[h]
                h_ls = td_lstreak[h]
            else:
                h_tg, h_twr, h_tsd, h_ls = 0, 0.5, 0.0, 0

            if last_day.get(a, -1) == day:
                a_tg = td_games[a]
                a_twr = td_wins[a] / a_tg if a_tg > 0 else 0.5
                a_tsd = td_sd[a]
                a_ls = td_lstreak[a]
            else:
                a_tg, a_twr, a_tsd, a_ls = 0, 0.5, 0.0, 0

            h_hrs = min((ts - last_ts[h]) / 3600.0, 168.0) if h in last_ts else 48.0
            a_hrs = min((ts - last_ts[a]) / 3600.0, 168.0) if a in last_ts else 48.0

            # H2H
            if h < a:
                rec = h2h.get((h, a))
                if rec:
                    hm, h_h2h_wr, h_h2h_sd = rec[0], rec[1] / rec[0], rec[2] / rec[0]
                else:
                    hm, h_h2h_wr, h_h2h_sd = 0, 0.5, 0.0
            else:
                rec = h2h.get((a, h))
                if rec:
                    hm, h_h2h_wr, h_h2h_sd = rec[0], 1.0 - (rec[1] / rec[0]), -(rec[2] / rec[0])
                else:
                    hm, h_h2h_wr, h_h2h_sd = 0, 0.5, 0.0

            feats[i] = (
                1.0 if bo_arr[i] == 7 else 0.0,
                h_e, a_e, e_diff, e_prob,
                h_g, a_g,
                h_w10, a_w10, h_w10 - a_w10,
                h_sd10, a_sd10, h_sd10 - a_sd10,
                h_vol, a_vol,
                h_tg, a_tg, h_tg - a_tg,
                h_twr, a_twr, h_twr - a_twr,
                h_tsd, a_tsd, h_tsd - a_tsd,
                h_ls, a_ls,
                h_hrs, a_hrs, h_hrs - a_hrs,
                hm, h_h2h_wr, h_h2h_sd,
                h_p10, a_p10, 0.5 * (h_p10 + a_p10),
            )

        # --- 2. UPDATE STATE WITH ACTUAL RESULT ---
        h_won = 1.0 if hs > as_ else 0.0
        sd = float(hs - as_)

        # Elo update
        delta = K * (h_won - e_prob)
        elo[h] = h_e + delta
        elo[a] = a_e - delta
        games_cnt[h] = h_g + 1
        games_cnt[a] = a_g + 1

        # Last-10 deques
        if h not in last10_w:
            last10_w[h] = deque(maxlen=10)
            last10_sd[h] = deque(maxlen=10)
            last10_pts[h] = deque(maxlen=10)
        if a not in last10_w:
            last10_w[a] = deque(maxlen=10)
            last10_sd[a] = deque(maxlen=10)
            last10_pts[a] = deque(maxlen=10)

        last10_w[h].append(h_won)
        last10_w[a].append(1.0 - h_won)
        last10_sd[h].append(sd)
        last10_sd[a].append(-sd)
        if tot_pts > 20:
            last10_pts[h].append(tot_pts)
            last10_pts[a].append(tot_pts)

        # Intraday updates
        for p, won_p, sd_p in ((h, h_won, sd), (a, 1.0 - h_won, -sd)):
            if last_day.get(p, -1) != day:
                last_day[p] = day
                td_games[p] = 1
                td_wins[p] = won_p
                td_sd[p] = sd_p
                td_lstreak[p] = 0 if won_p > 0.5 else 1
            else:
                td_games[p] += 1
                td_wins[p] += won_p
                td_sd[p] += sd_p
                td_lstreak[p] = 0 if won_p > 0.5 else (td_lstreak[p] + 1)
            last_ts[p] = ts

        # H2H update
        if h < a:
            key = (h, a)
            if key not in h2h:
                h2h[key] = [1, h_won, sd]
            else:
                h2h[key][0] += 1
                h2h[key][1] += h_won
                h2h[key][2] += sd
        else:
            key = (a, h)
            if key not in h2h:
                h2h[key] = [1, 1.0 - h_won, -sd]
            else:
                h2h[key][0] += 1
                h2h[key][1] += (1.0 - h_won)
                h2h[key][2] += (-sd)

    feat_df = pd.DataFrame(feats[valid_mask], columns=TT_FEATURES)
    meta_df = df.loc[valid_mask, ["MatchID", "Timestamp", "Date", "League", "BestOf", "HomeTeam", "AwayTeam", "HomeSets", "AwaySets", "TotalPts"]].reset_index(drop=True)
    return pd.concat([meta_df, feat_df], axis=1)