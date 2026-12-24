"""
V10 Production Inference Engine (35-Feature Markov + 7-Model Ensemble).
Uses your original 5L-trained models/v10_tt_ensemble.joblib.
"""
from __future__ import annotations

import os
from collections import deque

import joblib
import numpy as np
import pandas as pd

from features_tt import TT_FEATURES, load_tt_dataset
from features_tt_v18 import norm_league
import train_v10_tt as tv10

V10_PATH = os.path.join("models", "v10_tt_ensemble.joblib")
DEFAULT_DB_PATH = "tt_6model_predictions.db"
_CACHE: dict = {}

V10_TARGETS_MAP = [
    ("Home ML", "Moneyline", "Home ML", "Moneyline | Home ML", "cal_win"),
    ("Away ML", "Moneyline", "Away ML", "Moneyline | Away ML", "cal_win"),
    ("Home +1.5 Sets", "Set Handicap", "Home +1.5 Sets", "Set Handicap | Home +1.5 Sets", "cal_set"),
    ("Away +1.5 Sets", "Set Handicap", "Away +1.5 Sets", "Set Handicap | Away +1.5 Sets", "cal_set"),
    ("Home +2.5 Sets", "Set Handicap", "Home +2.5 Sets", "Set Handicap | Home +2.5 Sets", "cal_set"),
    ("Away +2.5 Sets", "Set Handicap", "Away +2.5 Sets", "Set Handicap | Away +2.5 Sets", "cal_set"),
]


class UnifiedV10State:
    """Bit-exact incremental 35-feature state matching features_tt.py."""

    def __init__(self):
        self.elo = {}
        self.games_cnt = {}
        self.last10_w = {}
        self.last10_sd = {}
        self.last10_pts = {}
        self.last_ts = {}
        self.last_day = {}
        self.td_games = {}
        self.td_wins = {}
        self.td_sd = {}
        self.td_lstreak = {}
        self.h2h = {}
        self.K = 24.0

    @staticmethod
    def _k(name: str) -> str:
        return str(name or "").strip().lower()

    def update_one(self, h_raw: str, a_raw: str, ts: int, hs: int, as_: int, tot_pts: float):
        if hs == as_ or (hs + as_) < 3:
            return
        h, a = self._k(h_raw), self._k(a_raw)
        day = int(ts // 86400)
        h_e, a_e = self.elo.get(h, 1500.0), self.elo.get(a, 1500.0)
        e_prob = 1.0 / (1.0 + 10.0 ** (-(h_e - a_e) / 400.0))

        h_won = 1.0 if hs > as_ else 0.0
        sd = float(hs - as_)
        delta = self.K * (h_won - e_prob)
        self.elo[h] = h_e + delta
        self.elo[a] = a_e - delta
        self.games_cnt[h] = self.games_cnt.get(h, 0) + 1
        self.games_cnt[a] = self.games_cnt.get(a, 0) + 1

        for p in (h, a):
            if p not in self.last10_w:
                self.last10_w[p] = deque(maxlen=10)
                self.last10_sd[p] = deque(maxlen=10)
                self.last10_pts[p] = deque(maxlen=10)

        self.last10_w[h].append(h_won)
        self.last10_w[a].append(1.0 - h_won)
        self.last10_sd[h].append(sd)
        self.last10_sd[a].append(-sd)
        if tot_pts > 20:
            self.last10_pts[h].append(tot_pts)
            self.last10_pts[a].append(tot_pts)

        for p, won_p, sd_p in ((h, h_won, sd), (a, 1.0 - h_won, -sd)):
            if self.last_day.get(p, -1) != day:
                self.last_day[p] = day
                self.td_games[p] = 1
                self.td_wins[p] = won_p
                self.td_sd[p] = sd_p
                self.td_lstreak[p] = 0 if won_p > 0.5 else 1
            else:
                self.td_games[p] += 1
                self.td_wins[p] += won_p
                self.td_sd[p] += sd_p
                self.td_lstreak[p] = 0 if won_p > 0.5 else (self.td_lstreak[p] + 1)
            self.last_ts[p] = ts

        if h < a:
            key = (h, a)
            rec = self.h2h.get(key)
            if rec is None:
                self.h2h[key] = [1, h_won, sd]
            else:
                rec[0] += 1; rec[1] += h_won; rec[2] += sd
        else:
            key = (a, h)
            rec = self.h2h.get(key)
            if rec is None:
                self.h2h[key] = [1, 1.0 - h_won, -sd]
            else:
                rec[0] += 1; rec[1] += (1.0 - h_won); rec[2] += (-sd)

    def extract(self, h_raw: str, a_raw: str, ts: int, bo: int) -> tuple[list[float], dict]:
        h, a = self._k(h_raw), self._k(a_raw)
        day = int(ts // 86400) if ts > 0 else 0
        h_e, a_e = self.elo.get(h, 1500.0), self.elo.get(a, 1500.0)
        e_diff = h_e - a_e
        e_prob = 1.0 / (1.0 + 10.0 ** (-e_diff / 400.0))
        h_g, a_g = self.games_cnt.get(h, 0), self.games_cnt.get(a, 0)

        hw_q, aw_q = self.last10_w.get(h), self.last10_w.get(a)
        hsd_q, asd_q = self.last10_sd.get(h), self.last10_sd.get(a)
        hp_q, ap_q = self.last10_pts.get(h), self.last10_pts.get(a)

        h_w10 = (sum(hw_q) / len(hw_q)) if hw_q else 0.5
        a_w10 = (sum(aw_q) / len(aw_q)) if aw_q else 0.5
        h_sd10 = (sum(hsd_q) / len(hsd_q)) if hsd_q else 0.0
        a_sd10 = (sum(asd_q) / len(asd_q)) if asd_q else 0.0
        h_vol = float(np.std(hsd_q)) if (hsd_q and len(hsd_q) >= 2) else 2.0
        a_vol = float(np.std(asd_q)) if (asd_q and len(asd_q) >= 2) else 2.0
        h_p10 = (sum(hp_q) / len(hp_q)) if hp_q else 72.0
        a_p10 = (sum(ap_q) / len(ap_q)) if ap_q else 72.0

        if self.last_day.get(h, -1) == day:
            h_tg, h_tsd, h_ls = self.td_games[h], self.td_sd[h], self.td_lstreak[h]
            h_twr = self.td_wins[h] / h_tg if h_tg > 0 else 0.5
        else:
            h_tg, h_twr, h_tsd, h_ls = 0, 0.5, 0.0, 0

        if self.last_day.get(a, -1) == day:
            a_tg, a_tsd, a_ls = self.td_games[a], self.td_sd[a], self.td_lstreak[a]
            a_twr = self.td_wins[a] / a_tg if a_tg > 0 else 0.5
        else:
            a_tg, a_twr, a_tsd, a_ls = 0, 0.5, 0.0, 0

        h_hrs = min(max(0.0, (ts - self.last_ts[h]) / 3600.0), 168.0) if (h in self.last_ts and ts > 0) else 48.0
        a_hrs = min(max(0.0, (ts - self.last_ts[a]) / 3600.0), 168.0) if (a in self.last_ts and ts > 0) else 48.0

        if h < a:
            rec = self.h2h.get((h, a))
            hm, h_h2h_wr, h_h2h_sd = (rec[0], rec[1] / rec[0], rec[2] / rec[0]) if rec else (0, 0.5, 0.0)
        else:
            rec = self.h2h.get((a, h))
            hm, h_h2h_wr, h_h2h_sd = (rec[0], 1.0 - rec[1] / rec[0], -rec[2] / rec[0]) if rec else (0, 0.5, 0.0)

        row_35 = [
            1.0 if bo == 7 else 0.0,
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
        ]
        meta = {"engine": "V10", "is_bo7": 1 if bo == 7 else 0, "is_blacklisted": False, "h_games": h_g, "a_games": a_g}
        return row_35, meta


def _feed_dataframe_to_state(st: UnifiedV10State, df: pd.DataFrame):
    ts_arr = df["Timestamp"].values.astype(np.int64)
    h_arr = df["HomeTeam"].astype(str).values
    a_arr = df["AwayTeam"].astype(str).values
    hs_arr = df["HomeSets"].values.astype(np.int32)
    as_arr = df["AwaySets"].values.astype(np.int32)
    pts_arr = df["TotalPts"].fillna(0.0).values.astype(np.float32)
    for k in range(len(df)):
        st.update_one(h_arr[k], a_arr[k], int(ts_arr[k]), int(hs_arr[k]), int(as_arr[k]), float(pts_arr[k]))


def _load_bundle(load_state: bool = True) -> dict:
    if "v10" not in _CACHE:
        if not os.path.exists(V10_PATH):
            raise FileNotFoundError(f"Missing {V10_PATH}.")
        _CACHE["v10"] = joblib.load(V10_PATH)
    if load_state and "state" not in _CACHE:
        df = load_tt_dataset("data")
        st = UnifiedV10State()
        _feed_dataframe_to_state(st, df)
        _CACHE["state"] = st
        _CACHE["max_csv_ts"] = int(df["Timestamp"].max()) if len(df) else 0
    return _CACHE


def run_v10_engine(match_data: dict) -> dict:
    bundle = _load_bundle(load_state=True)
    art, st = bundle["v10"], bundle["state"]
    bo = 7 if ("masters" in str(match_data.get("league") or "").lower() or int(match_data.get("best_of") or 5) == 7) else 5
    ts = int(match_data.get("start_ts") or 0)

    row_35, meta = st.extract(match_data["home_team"], match_data["away_team"], ts, bo)
    X_df = pd.DataFrame([row_35], columns=TT_FEATURES).astype(np.float32)
    sp, _ = tv10.predict_suite(art["models"], art["meta"], X_df)
    mk = tv10.tt_markov_probs(sp, np.array([1.0 if bo == 7 else 0.0], dtype=np.float32))

    markets = []
    for t_name, m_cat, out_lbl, u_key, cal_key in V10_TARGETS_MAP:
        pv = float(art[cal_key].predict(mk[t_name])[0])
        markets.append({
            "market": m_cat, "outcome": out_lbl, "u_key": u_key,
            "prob_pct": round(pv * 100.0, 2),
            "fair_odds": round(1.0 / max(min(pv, 0.992), 0.01), 3),
        })
    return {"markets": markets, "meta": meta}