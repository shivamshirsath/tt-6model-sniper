"""
Lightweight V10 Inference Engine (7-Model Set-Strength Stack + Markov + Isotonic)
Also provides _feed_dataframe_to_state & _build_feature_row for engine_tt_v12.py.
"""
from __future__ import annotations

import os
from collections import deque
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join("models", "v10_tt_ensemble.joblib")
DEFAULT_DB_PATH = "tt_option_b_sniper.db"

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

MARKET_UKEYS = {
    "Home ML": ("Moneyline", "Moneyline | Home ML"),
    "Away ML": ("Moneyline", "Moneyline | Away ML"),
    "Home +1.5 Sets": ("Set Handicap", "Set Handicap | Home +1.5 Sets"),
    "Away +1.5 Sets": ("Set Handicap", "Set Handicap | Away +1.5 Sets"),
    "Home +2.5 Sets": ("Set Handicap", "Set Handicap | Home +2.5 Sets"),
    "Away +2.5 Sets": ("Set Handicap", "Set Handicap | Away +2.5 Sets"),
}

_CACHE = {
    "bundle": None,
    "state": None,
    "max_csv_ts": 0,
}


def _load_bundle():
    if _CACHE["bundle"] is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Missing {MODEL_PATH}. Copy v10_tt_ensemble.joblib into models/.")
        _CACHE["bundle"] = joblib.load(MODEL_PATH)
    return _CACHE["bundle"]


def _get_field(st, key: str, default=None):
    if isinstance(st, dict):
        return st.get(key, default)
    return getattr(st, key, default)


def _feed_dataframe_to_state(st, df: pd.DataFrame):
    """Replays finished matches into v10_state (exact features_tt.py update logic)."""
    if df is None or df.empty:
        return
    elo = _get_field(st, "elo", {})
    games_cnt = _get_field(st, "games_cnt", {})
    last10_w = _get_field(st, "last10_w", {})
    last10_sd = _get_field(st, "last10_sd", {})
    last10_pts = _get_field(st, "last10_pts", {})
    last_ts = _get_field(st, "last_ts", {})
    last_day = _get_field(st, "last_day", {})
    td_games = _get_field(st, "td_games", {})
    td_wins = _get_field(st, "td_wins", {})
    td_sd = _get_field(st, "td_sd", {})
    td_lstreak = _get_field(st, "td_lstreak", {})
    h2h = _get_field(st, "h2h", {})

    K = 24.0
    for row in df.itertuples(index=False):
        h = str(getattr(row, "HomeTeam", "") or "").strip()
        a = str(getattr(row, "AwayTeam", "") or "").strip()
        ts = int(getattr(row, "Timestamp", 0) or 0)
        hs = int(getattr(row, "HomeSets", 0) or 0)
        as_ = int(getattr(row, "AwaySets", 0) or 0)
        tot_pts = float(getattr(row, "TotalPts", 0.0) or 0.0)
        if not h or not a or h == a or hs == as_:
            continue

        day = ts // 86400
        h_e = float(elo.get(h, 1500.0))
        a_e = float(elo.get(a, 1500.0))
        e_prob = 1.0 / (1.0 + 10.0 ** (-(h_e - a_e) / 400.0))

        h_won = 1.0 if hs > as_ else 0.0
        sd = float(hs - as_)

        delta = K * (h_won - e_prob)
        elo[h] = h_e + delta
        elo[a] = a_e - delta
        games_cnt[h] = int(games_cnt.get(h, 0)) + 1
        games_cnt[a] = int(games_cnt.get(a, 0)) + 1

        for p in (h, a):
            if p not in last10_w:
                last10_w[p] = deque(maxlen=10)
                last10_sd[p] = deque(maxlen=10)
                last10_pts[p] = deque(maxlen=10)

        last10_w[h].append(h_won)
        last10_w[a].append(1.0 - h_won)
        last10_sd[h].append(sd)
        last10_sd[a].append(-sd)
        if tot_pts > 20.0:
            last10_pts[h].append(tot_pts)
            last10_pts[a].append(tot_pts)

        for p, won_p, sd_p in ((h, h_won, sd), (a, 1.0 - h_won, -sd)):
            if last_day.get(p, -1) != day:
                last_day[p] = day
                td_games[p] = 1
                td_wins[p] = won_p
                td_sd[p] = sd_p
                td_lstreak[p] = 0 if won_p > 0.5 else 1
            else:
                td_games[p] = int(td_games.get(p, 0)) + 1
                td_wins[p] = float(td_wins.get(p, 0.0)) + won_p
                td_sd[p] = float(td_sd.get(p, 0.0)) + sd_p
                td_lstreak[p] = 0 if won_p > 0.5 else (int(td_lstreak.get(p, 0)) + 1)
            last_ts[p] = ts

        if h < a:
            key, w1, s1 = (h, a), h_won, sd
        else:
            key, w1, s1 = (a, h), 1.0 - h_won, -sd
        if key not in h2h:
            h2h[key] = [1, w1, s1]
        else:
            h2h[key][0] += 1
            h2h[key][1] += w1
            h2h[key][2] += s1


def _build_feature_row(st, match: dict) -> np.ndarray:
    """Builds the exact 35 TT_FEATURES vector from v10_state for a single match."""
    h = str(match.get("home_team") or "").strip()
    a = str(match.get("away_team") or "").strip()
    ts = int(match.get("start_ts") or 0)
    day = ts // 86400
    is_bo7 = 1.0 if int(match.get("best_of") or 5) == 7 else 0.0

    elo = _get_field(st, "elo", {}) or {}
    games_cnt = _get_field(st, "games_cnt", {}) or {}
    last10_w = _get_field(st, "last10_w", {}) or {}
    last10_sd = _get_field(st, "last10_sd", {}) or {}
    last10_pts = _get_field(st, "last10_pts", {}) or {}
    last_ts = _get_field(st, "last_ts", {}) or {}
    last_day = _get_field(st, "last_day", {}) or {}
    td_games = _get_field(st, "td_games", {}) or {}
    td_wins = _get_field(st, "td_wins", {}) or {}
    td_sd = _get_field(st, "td_sd", {}) or {}
    td_lstreak = _get_field(st, "td_lstreak", {}) or {}
    h2h = _get_field(st, "h2h", {}) or {}

    h_e = float(elo.get(h, 1500.0))
    a_e = float(elo.get(a, 1500.0))
    e_diff = h_e - a_e
    e_prob = 1.0 / (1.0 + 10.0 ** (-e_diff / 400.0))

    h_g = int(games_cnt.get(h, 0))
    a_g = int(games_cnt.get(a, 0))

    hw_q, aw_q = last10_w.get(h) or [], last10_w.get(a) or []
    hsd_q, asd_q = last10_sd.get(h) or [], last10_sd.get(a) or []
    hp_q, ap_q = last10_pts.get(h) or [], last10_pts.get(a) or []

    h_w10 = (sum(hw_q) / len(hw_q)) if hw_q else 0.5
    a_w10 = (sum(aw_q) / len(aw_q)) if aw_q else 0.5
    h_sd10 = (sum(hsd_q) / len(hsd_q)) if hsd_q else 0.0
    a_sd10 = (sum(asd_q) / len(asd_q)) if asd_q else 0.0
    h_vol = float(np.std(hsd_q)) if len(hsd_q) >= 2 else 2.0
    a_vol = float(np.std(asd_q)) if len(asd_q) >= 2 else 2.0
    h_p10 = (sum(hp_q) / len(hp_q)) if hp_q else 72.0
    a_p10 = (sum(ap_q) / len(ap_q)) if ap_q else 72.0

    if last_day.get(h, -1) == day:
        h_tg = int(td_games.get(h, 0))
        h_twr = (float(td_wins.get(h, 0.0)) / h_tg) if h_tg > 0 else 0.5
        h_tsd = float(td_sd.get(h, 0.0))
        h_ls = int(td_lstreak.get(h, 0))
    else:
        h_tg, h_twr, h_tsd, h_ls = 0, 0.5, 0.0, 0

    if last_day.get(a, -1) == day:
        a_tg = int(td_games.get(a, 0))
        a_twr = (float(td_wins.get(a, 0.0)) / a_tg) if a_tg > 0 else 0.5
        a_tsd = float(td_sd.get(a, 0.0))
        a_ls = int(td_lstreak.get(a, 0))
    else:
        a_tg, a_twr, a_tsd, a_ls = 0, 0.5, 0.0, 0

    h_hrs = min(max(0.0, (ts - int(last_ts[h])) / 3600.0), 168.0) if h in last_ts else 48.0
    a_hrs = min(max(0.0, (ts - int(last_ts[a])) / 3600.0), 168.0) if a in last_ts else 48.0

    if h < a:
        rec = h2h.get((h, a))
        hm, h_h2h_wr, h_h2h_sd = (rec[0], rec[1] / rec[0], rec[2] / rec[0]) if rec else (0, 0.5, 0.0)
    else:
        rec = h2h.get((a, h))
        hm, h_h2h_wr, h_h2h_sd = (rec[0], 1.0 - (rec[1] / rec[0]), -(rec[2] / rec[0])) if rec else (0, 0.5, 0.0)

    vec = np.array([[
        is_bo7,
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
    ]], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _tt_markov_probs(p_set: float, is_bo7: int) -> dict[str, float]:
    p = float(np.clip(p_set, 0.05, 0.95))
    q = 1.0 - p
    if is_bo7 == 1:
        h_ml = (p ** 4) * (1.0 + 4.0 * q + 10.0 * (q ** 2) + 20.0 * (q ** 3))
        a_ml = 1.0 - h_ml
        h_p15 = h_ml + 20.0 * (p ** 3) * (q ** 4)
        a_p15 = a_ml + 20.0 * (q ** 3) * (p ** 4)
        h_p25 = h_p15 + 10.0 * (p ** 2) * (q ** 4)
        a_p25 = a_p15 + 10.0 * (q ** 2) * (p ** 4)
    else:
        h_ml = (p ** 3) * (1.0 + 3.0 * q + 6.0 * (q ** 2))
        a_ml = 1.0 - h_ml
        h_p15 = h_ml + 6.0 * (p ** 2) * (q ** 3)
        a_p15 = a_ml + 6.0 * (q ** 2) * (p ** 3)
        h_p25 = 1.0 - (q ** 3)
        a_p25 = 1.0 - (p ** 3)
    return {
        "Home ML": h_ml, "Away ML": a_ml,
        "Home +1.5 Sets": h_p15, "Away +1.5 Sets": a_p15,
        "Home +2.5 Sets": h_p25, "Away +2.5 Sets": a_p25,
    }


def run_v10_engine(match: dict) -> dict:
    bundle = _load_bundle()
    st = _CACHE["state"]
    if st is None:
        raise RuntimeError("V10 state not loaded. Load data/v10_state.joblib first.")

    is_bo7 = 1 if int(match.get("best_of") or 5) == 7 else 0
    X_vec = _build_feature_row(st, match)
    X_df = pd.DataFrame(X_vec, columns=TT_FEATURES)

    indiv = np.column_stack([np.clip(m.predict(X_df), 0.05, 0.95) for m in bundle["models"].values()])
    sp = float(np.clip(bundle["meta"].predict(indiv)[0], 0.05, 0.95))
    mk = _tt_markov_probs(sp, is_bo7)

    markets = []
    for outcome_lbl, (mkt_name, u_key) in MARKET_UKEYS.items():
        cal = bundle["cal_win"] if "ML" in outcome_lbl else bundle["cal_set"]
        prob = float(cal.predict([mk[outcome_lbl]])[0])
        markets.append({
            "u_key": u_key,
            "market": mkt_name,
            "outcome": outcome_lbl,
            "prob_pct": round(prob * 100.0, 2),
            "fair_odds": round(1.0 / max(prob, 0.01), 2),
        })

    return {
        "meta": {"is_bo7": is_bo7, "is_blacklisted": False},
        "markets": markets,
    }