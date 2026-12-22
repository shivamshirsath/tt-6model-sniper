"""
V19 Production Inference Engine + Isolated SQLite Store (`v19_predictions`).
Bit-exact 195-feature incremental state matching features_tt_v19.py & train_v19_tt.py.
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from collections import deque
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from features_tt_v19 import (
    SCORELINE_TO_IDX,
    TT_FEATURES_V19,
    _fast_std,
    _norm_cdf,
    _trueskill_v_w,
    league_group,
    load_tt_dataset,
    mirror_features_v19,
    norm_league,
    norm_name,
)
from train_v19_tt import (
    CANONICAL_TARGETS,
    CTX_IDX,
    HAS_TORCH,
    SCORELINE_MAP,
    _build_tree_frames,
    _meta_features,
    _nn_predict,
    bo5_markov_canonical,
)

if HAS_TORCH:
    import torch
    from train_v19_tt import PeriodicDCNResNetV19

MODEL_DIR = "models"
V19_PATH = os.path.join(MODEL_DIR, "v19_tt_master.joblib")
DEFAULT_DB_PATH = "v19_tt_predictions.db"
_CACHE: dict = {}

V19_TARGETS_MAP = [
    ("Home ML", "Moneyline", "Home ML", "Moneyline | Home ML"),
    ("Away ML", "Moneyline", "Away ML", "Moneyline | Away ML"),
    ("Home -1.5 Sets", "Set Handicap", "Home -1.5 Sets", "Set Handicap | Home -1.5 Sets"),
    ("Away -1.5 Sets", "Set Handicap", "Away -1.5 Sets", "Set Handicap | Away -1.5 Sets"),
    ("Home +1.5 Sets", "Set Handicap", "Home +1.5 Sets", "Set Handicap | Home +1.5 Sets"),
    ("Away +1.5 Sets", "Set Handicap", "Away +1.5 Sets", "Set Handicap | Away +1.5 Sets"),
    ("Home +2.5 Sets", "Set Handicap", "Home +2.5 Sets", "Set Handicap | Home +2.5 Sets"),
    ("Away +2.5 Sets", "Set Handicap", "Away +2.5 Sets", "Set Handicap | Away +2.5 Sets"),
    ("Over 3.5 Sets", "Total Sets", "Over 3.5 Sets", "Total Sets | Over 3.5 Sets"),
    ("Under 3.5 Sets", "Total Sets", "Under 3.5 Sets", "Total Sets | Under 3.5 Sets"),
]

SHARP_LEAGUES = {
    "challenger",
    "ctt 21. world championship",
    "czech republic. tt star series",
    "setka cup. montreal",
    "setka cup. london",
    "russia. league dv",
    "masters. argentina",
    "setka cup. tokyo",
    "setka cup. tokyo. women",
    "setka cup. rome",
    "setka cup. beijing",
    "setka cup. seoul",
    "pro league. minsk",
    "setka cup. mexico",
}

BLACKLIST_LEAGUES = {
    "masters. russia",
    "masters. russia. women",
    "masters. poland",
    "masters. spain",
    "masters. china",
    "setka cup. paris",
    "setka cup. prague",
    "tt-cup. poland",
    "tt-cup. czech republic",
    "pro league. czech republic",
}


# =====================================================================
# ISOLATED V19 SQLITE STORAGE
# =====================================================================
def _connect_v19_db(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=10000;")
    return conn


def init_v19_db(db_path: str = DEFAULT_DB_PATH):
    with _connect_v19_db(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS v19_predictions (
                match_id INTEGER PRIMARY KEY,
                output_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_v19_prediction(match_id: int, output: dict, db_path: str = DEFAULT_DB_PATH):
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with _connect_v19_db(db_path) as conn:
        conn.execute(
            """
            INSERT INTO v19_predictions (match_id, output_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(match_id) DO UPDATE SET
                output_json = excluded.output_json,
                updated_at = excluded.updated_at
            """,
            (int(match_id), json.dumps(output), now_iso),
        )
        conn.commit()


def save_v19_predictions_bulk(items: list[tuple[int, dict]], db_path: str = DEFAULT_DB_PATH):
    if not items:
        return
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    rows = [(int(mid), json.dumps(out), now_iso) for mid, out in items]
    with _connect_v19_db(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO v19_predictions (match_id, output_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(match_id) DO UPDATE SET
                output_json = excluded.output_json,
                updated_at = excluded.updated_at
            """,
            rows,
        )
        conn.commit()


def get_v19_prediction(match_id: int, db_path: str = DEFAULT_DB_PATH) -> dict | None:
    try:
        with _connect_v19_db(db_path) as conn:
            row = conn.execute(
                "SELECT output_json FROM v19_predictions WHERE match_id = ?",
                (int(match_id),),
            ).fetchone()
        return json.loads(row[0]) if row and row[0] else None
    except Exception:
        return None


def get_all_v19_predictions(db_path: str = DEFAULT_DB_PATH) -> dict[int, dict]:
    try:
        with _connect_v19_db(db_path) as conn:
            rows = conn.execute("SELECT match_id, output_json FROM v19_predictions").fetchall()
        out = {}
        for mid, raw_js in rows:
            try:
                out[int(mid)] = json.loads(raw_js)
            except Exception:
                pass
        return out
    except Exception:
        return {}


def delete_v19_prediction(match_id: int, db_path: str = DEFAULT_DB_PATH):
    try:
        with _connect_v19_db(db_path) as conn:
            conn.execute("DELETE FROM v19_predictions WHERE match_id = ?", (int(match_id),))
            conn.commit()
    except Exception:
        pass


# =====================================================================
# LEAGUE & BEST-OF HELPERS
# =====================================================================
def normalize_league_v19(raw_league: str, known_keys_lower: list[str]) -> str:
    s = re.sub(r"\s+", " ", norm_league(raw_league)).lower()
    for prefix in ("table tennis.", "table tennis -", "table tennis:"):
        if s.startswith(prefix):
            s = s[len(prefix):].strip()
    if s in known_keys_lower:
        return s
    matches = [k for k in known_keys_lower if s.startswith(k + ".") or s.startswith(k + " ")]
    if matches:
        return max(matches, key=len)
    return s


def _resolve_best_of(match_data: dict) -> int:
    if "masters" in str(match_data.get("league") or "").lower():
        return 7
    try:
        return 7 if int(match_data.get("best_of") or 5) == 7 else 5
    except Exception:
        return 5


def _bo7_markov_probs(p_set: np.ndarray) -> dict[str, np.ndarray]:
    p = np.clip(p_set, 0.04, 0.96)
    q = 1.0 - p
    h_ml = (p ** 4) * (1.0 + 4.0 * q + 10.0 * (q ** 2) + 20.0 * (q ** 3))
    a_ml = 1.0 - h_ml
    h_m15 = (p ** 4) * (1.0 + 4.0 * q + 10.0 * (q ** 2))
    a_m15 = (q ** 4) * (1.0 + 4.0 * p + 10.0 * (p ** 2))
    h_p15 = 1.0 - a_m15
    a_p15 = 1.0 - h_m15
    h_p25 = h_p15 + 10.0 * (p ** 2) * (q ** 4)
    a_p25 = a_p15 + 10.0 * (q ** 2) * (p ** 4)
    return {
        "Home ML": h_ml, "Away ML": a_ml,
        "Home -1.5 Sets": h_m15, "Away -1.5 Sets": a_m15,
        "Home +1.5 Sets": h_p15, "Away +1.5 Sets": a_p15,
        "Home +2.5 Sets": h_p25, "Away +2.5 Sets": a_p25,
        "Over 3.5 Sets": np.ones_like(p), "Under 3.5 Sets": np.zeros_like(p),
    }


# =====================================================================
# SINGLE-PASS INCREMENTAL V19 STATE (195 FEATURES — BIT-EXACT)
# =====================================================================
class UnifiedV19State:
    MU0 = 25.0
    SIGMA0 = 25.0 / 3.0
    BETA = 25.0 / 6.0
    TAU = 25.0 / 300.0
    TWO_BETA_SQ = 2.0 * (25.0 / 6.0) ** 2
    SC_PRIOR = [1.5, 2.2, 2.0, 2.0, 2.2, 1.5]
    SC_PRIOR_SUM = 11.4
    EMA_ALPHA = 0.25
    H2H_HALF_LIFE_DAYS = 60.0
    SEVEN_DAYS_SEC = 604800
    ONE_DAY_SEC = 86400
    REMATCH_WINDOW_SEC = 43200

    def __init__(self, session_gap_sec: int = 14400):
        self.session_gap_sec = session_gap_sec
        self.elo_slow, self.elo_fast, self.mov_elo, self.lg_elo = {}, {}, {}, {}
        self.rd_map, self.games_cnt, self.lg_games_cnt = {}, {}, {}
        self.ts_mu, self.ts_sig = {}, {}
        self.sov_ema, self.sol_ema = {}, {}
        self.ema_wr, self.ema_ss = {}, {}
        self.last20_w = {}
        self.last10_nsd, self.last10_opp, self.last10_res = {}, {}, {}
        self.last10_sweep, self.last10_dec, self.last10_clutch, self.last10_pps = {}, {}, {}, {}
        self.fav_stats, self.dog_stats = {}, {}
        self.sc_counts = {}
        self.rec_res1_5, self.rec_res2_5 = {}, {}
        self.last_ts = {}
        self.sess_games, self.sess_sets, self.sess_wins = {}, {}, {}
        self.sess_ss_sum, self.sess_elo_chg, self.sess_lstreak, self.sess_wstreak = {}, {}, {}, {}
        self.ts_7d, self.ts_24h = {}, {}
        self.h2h, self.h2h_last5 = {}, {}
        self.lg_cnt, self.lg_pps_sum, self.lg_pps_cnt, self.lg_gap_ema = {}, {}, {}, {}
        self.lg_bo5_stats = {}

    def update_batch(self, batch: list[tuple]):
        pre_list = []
        for h, a, lg_l, ts, bo, hs, as_, tot_pts in batch:
            h_sec_rest = max(0, ts - self.last_ts[h]) if h in self.last_ts else 172800
            a_sec_rest = max(0, ts - self.last_ts[a]) if a in self.last_ts else 172800
            h_rd = min(250.0, math.sqrt(self.rd_map.get(h, 250.0) ** 2 + 324.0 * min(h_sec_rest / 86400.0, 60.0)))
            a_rd = min(250.0, math.sqrt(self.rd_map.get(a, 250.0) ** 2 + 324.0 * min(a_sec_rest / 86400.0, 60.0)))

            h_es, a_es = self.elo_slow.get(h, 1500.0), self.elo_slow.get(a, 1500.0)
            es_prob = 1.0 / (1.0 + 10.0 ** (-(h_es - a_es) / 400.0))
            h_ef, a_ef = self.elo_fast.get(h, 1500.0), self.elo_fast.get(a, 1500.0)
            ef_prob = 1.0 / (1.0 + 10.0 ** (-(h_ef - a_ef) / 400.0))
            h_mv, a_mv = self.mov_elo.get(h, 1500.0), self.mov_elo.get(a, 1500.0)
            mv_set_prob = 1.0 / (1.0 + 10.0 ** (-(h_mv - a_mv) / 350.0))
            h_le, a_le = self.lg_elo.get((lg_l, h), 1500.0), self.lg_elo.get((lg_l, a), 1500.0)
            le_prob = 1.0 / (1.0 + 10.0 ** (-(h_le - a_le) / 400.0))
            h_tm, a_tm = self.ts_mu.get(h, self.MU0), self.ts_mu.get(a, self.MU0)

            pre_list.append((
                h_rd, a_rd, h_sec_rest, a_sec_rest,
                h_es, a_es, es_prob, ef_prob, mv_set_prob, le_prob, h_tm, a_tm,
            ))

        for (h, a, lg_l, ts, bo, hs, as_, tot_pts), pre in zip(batch, pre_list):
            tot_sets = hs + as_
            if tot_sets < 3 or hs == as_:
                continue
            (
                h_rd, a_rd, h_sec_rest, a_sec_rest,
                h_es, a_es, es_prob, ef_prob, mv_set_prob, le_prob, h_tm, a_tm,
            ) = pre

            sets_to_win = 4.0 if bo == 7 else 3.0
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
            self.elo_slow[h] = self.elo_slow.get(h, 1500.0) + delta_slow_h
            self.elo_slow[a] = self.elo_slow.get(a, 1500.0) + delta_slow_a

            delta_fast = 40.0 * (h_won - ef_prob)
            self.elo_fast[h] = self.elo_fast.get(h, 1500.0) + delta_fast
            self.elo_fast[a] = self.elo_fast.get(a, 1500.0) - delta_fast

            self.mov_elo[h] = self.mov_elo.get(h, 1500.0) + k_mov_h * set_res
            self.mov_elo[a] = self.mov_elo.get(a, 1500.0) - k_mov_a * set_res

            delta_lg = 24.0 * (h_won - le_prob)
            self.lg_elo[(lg_l, h)] = self.lg_elo.get((lg_l, h), 1500.0) + delta_lg
            self.lg_elo[(lg_l, a)] = self.lg_elo.get((lg_l, a), 1500.0) - delta_lg

            self.rd_map[h] = max(35.0, h_rd * 0.94)
            self.rd_map[a] = max(35.0, a_rd * 0.94)

            h_m_cur = self.ts_mu.get(h, self.MU0)
            a_m_cur = self.ts_mu.get(a, self.MU0)
            h_s_cur = math.sqrt(self.ts_sig.get(h, self.SIGMA0) ** 2 + self.TAU * self.TAU)
            a_s_cur = math.sqrt(self.ts_sig.get(a, self.SIGMA0) ** 2 + self.TAU * self.TAU)
            c_val = math.sqrt(h_s_cur * h_s_cur + a_s_cur * a_s_cur + self.TWO_BETA_SQ)
            if h_won > 0.5:
                v, w = _trueskill_v_w((h_m_cur - a_m_cur) / c_val)
                self.ts_mu[h] = h_m_cur + (h_s_cur * h_s_cur / c_val) * v
                self.ts_mu[a] = a_m_cur - (a_s_cur * a_s_cur / c_val) * v
                self.sov_ema[h] = 0.85 * self.sov_ema.get(h, self.MU0) + 0.15 * a_tm
                self.sol_ema[a] = 0.85 * self.sol_ema.get(a, self.MU0) + 0.15 * h_tm
            else:
                v, w = _trueskill_v_w((a_m_cur - h_m_cur) / c_val)
                self.ts_mu[a] = a_m_cur + (a_s_cur * a_s_cur / c_val) * v
                self.ts_mu[h] = h_m_cur - (h_s_cur * h_s_cur / c_val) * v
                self.sov_ema[a] = 0.85 * self.sov_ema.get(a, self.MU0) + 0.15 * h_tm
                self.sol_ema[h] = 0.85 * self.sol_ema.get(h, self.MU0) + 0.15 * a_tm
            self.ts_sig[h] = max(1.2, h_s_cur * math.sqrt(max(0.05, 1.0 - (h_s_cur * h_s_cur / (c_val * c_val)) * w)))
            self.ts_sig[a] = max(1.2, a_s_cur * math.sqrt(max(0.05, 1.0 - (a_s_cur * a_s_cur / (c_val * c_val)) * w)))

            self.games_cnt[h] = self.games_cnt.get(h, 0) + 1
            self.games_cnt[a] = self.games_cnt.get(a, 0) + 1
            self.lg_games_cnt[(lg_l, h)] = self.lg_games_cnt.get((lg_l, h), 0) + 1
            self.lg_games_cnt[(lg_l, a)] = self.lg_games_cnt.get((lg_l, a), 0) + 1

            self.ema_wr[h] = (1.0 - self.EMA_ALPHA) * self.ema_wr.get(h, 0.5) + self.EMA_ALPHA * h_won
            self.ema_wr[a] = (1.0 - self.EMA_ALPHA) * self.ema_wr.get(a, 0.5) + self.EMA_ALPHA * (1.0 - h_won)
            self.ema_ss[h] = (1.0 - self.EMA_ALPHA) * self.ema_ss.get(h, 0.5) + self.EMA_ALPHA * h_ss
            self.ema_ss[a] = (1.0 - self.EMA_ALPHA) * self.ema_ss.get(a, 0.5) + self.EMA_ALPHA * a_ss

            h_r1_v = 1.0 if hs >= 1 else 0.0
            a_r1_v = 1.0 if as_ >= 1 else 0.0
            h_r2_v = 1.0 if (hs - as_) >= -1 else 0.0
            a_r2_v = 1.0 if (as_ - hs) >= -1 else 0.0

            if es_prob >= 0.55:
                st_f = self.fav_stats.get(h)
                if st_f is None:
                    self.fav_stats[h] = [1.0, h_won, h_sweep]
                else:
                    st_f[0] = st_f[0] * 0.97 + 1.0
                    st_f[1] = st_f[1] * 0.97 + h_won
                    st_f[2] = st_f[2] * 0.97 + h_sweep
                st_d = self.dog_stats.get(a)
                if st_d is None:
                    self.dog_stats[a] = [1.0, a_r1_v, a_r2_v]
                else:
                    st_d[0] = st_d[0] * 0.97 + 1.0
                    st_d[1] = st_d[1] * 0.97 + a_r1_v
                    st_d[2] = st_d[2] * 0.97 + a_r2_v
            elif es_prob <= 0.45:
                st_f = self.fav_stats.get(a)
                if st_f is None:
                    self.fav_stats[a] = [1.0, 1.0 - h_won, a_sweep]
                else:
                    st_f[0] = st_f[0] * 0.97 + 1.0
                    st_f[1] = st_f[1] * 0.97 + (1.0 - h_won)
                    st_f[2] = st_f[2] * 0.97 + a_sweep
                st_d = self.dog_stats.get(h)
                if st_d is None:
                    self.dog_stats[h] = [1.0, h_r1_v, h_r2_v]
                else:
                    st_d[0] = st_d[0] * 0.97 + 1.0
                    st_d[1] = st_d[1] * 0.97 + h_r1_v
                    st_d[2] = st_d[2] * 0.97 + h_r2_v

            for p in (h, a):
                if p not in self.last20_w:
                    self.last20_w[p] = deque(maxlen=20)
                    self.last10_nsd[p] = deque(maxlen=10)
                    self.last10_opp[p] = deque(maxlen=10)
                    self.last10_res[p] = deque(maxlen=10)
                    self.last10_sweep[p] = deque(maxlen=10)
                    self.last10_dec[p] = deque(maxlen=10)
                    self.last10_clutch[p] = deque(maxlen=10)
                    self.last10_pps[p] = deque(maxlen=10)
                    self.rec_res1_5[p] = deque(maxlen=5)
                    self.rec_res2_5[p] = deque(maxlen=5)
                    self.ts_7d[p] = deque()
                    self.ts_24h[p] = deque()

            self.last20_w[h].append(h_won)
            self.last20_w[a].append(1.0 - h_won)
            self.last10_nsd[h].append(norm_sd)
            self.last10_nsd[a].append(-norm_sd)
            self.last10_opp[h].append(a_es)
            self.last10_opp[a].append(h_es)
            self.last10_res[h].append(set_res)
            self.last10_res[a].append(-set_res)
            self.last10_sweep[h].append(h_sweep)
            self.last10_sweep[a].append(a_sweep)
            self.last10_dec[h].append(is_decider)
            self.last10_dec[a].append(is_decider)
            if is_decider > 0.5:
                self.last10_clutch[h].append(h_won)
                self.last10_clutch[a].append(1.0 - h_won)

            self.rec_res1_5[h].append(h_r1_v)
            self.rec_res1_5[a].append(a_r1_v)
            self.rec_res2_5[h].append(h_r2_v)
            self.rec_res2_5[a].append(a_r2_v)

            if bo == 5 and (hs, as_) in SCORELINE_TO_IDX:
                for p, sc_i in ((h, SCORELINE_TO_IDX[(hs, as_)]), (a, SCORELINE_TO_IDX[(as_, hs)])):
                    arr = self.sc_counts.get(p)
                    if arr is None:
                        arr = [0.0] * 6
                        self.sc_counts[p] = arr
                    else:
                        for c_i in range(6):
                            arr[c_i] *= 0.96
                    arr[sc_i] += 1.0

                ov35_v = 1.0 if tot_sets >= 4 else 0.0
                sw_v = 1.0 if min(hs, as_) == 0 else 0.0
                lb5 = self.lg_bo5_stats.get(lg_l)
                if lb5 is None:
                    self.lg_bo5_stats[lg_l] = [1, ov35_v, sw_v]
                else:
                    lb5[0] += 1
                    lb5[1] += ov35_v
                    lb5[2] += sw_v

            if tot_pts > 20.0:
                pps = tot_pts / tot_sets
                self.last10_pps[h].append(pps)
                self.last10_pps[a].append(pps)
                self.lg_pps_sum[lg_l] = self.lg_pps_sum.get(lg_l, 0.0) + pps
                self.lg_pps_cnt[lg_l] = self.lg_pps_cnt.get(lg_l, 0) + 1
            self.lg_cnt[lg_l] = self.lg_cnt.get(lg_l, 0) + 1
            self.lg_gap_ema[lg_l] = 0.98 * self.lg_gap_ema.get(lg_l, 80.0) + 0.02 * abs(h_es - a_es)

            for p, won_p, ss_p, echg_p, sec_gap in (
                (h, h_won, h_ss, delta_slow_h, h_sec_rest),
                (a, 1.0 - h_won, a_ss, delta_slow_a, a_sec_rest),
            ):
                if p not in self.last_ts or sec_gap >= self.session_gap_sec:
                    self.sess_games[p] = 1
                    self.sess_sets[p] = tot_sets
                    self.sess_wins[p] = won_p
                    self.sess_ss_sum[p] = ss_p
                    self.sess_elo_chg[p] = echg_p
                    self.sess_lstreak[p] = 0 if won_p > 0.5 else 1
                    self.sess_wstreak[p] = 1 if won_p > 0.5 else 0
                else:
                    self.sess_games[p] += 1
                    self.sess_sets[p] += tot_sets
                    self.sess_wins[p] += won_p
                    self.sess_ss_sum[p] += ss_p
                    self.sess_elo_chg[p] += echg_p
                    self.sess_lstreak[p] = 0 if won_p > 0.5 else (self.sess_lstreak[p] + 1)
                    self.sess_wstreak[p] = (self.sess_wstreak[p] + 1) if won_p > 0.5 else 0
                self.last_ts[p] = ts
                q7 = self.ts_7d[p]
                while q7 and (ts - q7[0]) > self.SEVEN_DAYS_SEC:
                    q7.popleft()
                q7.append(ts)
                q24 = self.ts_24h[p]
                while q24 and (ts - q24[0][0]) > self.ONE_DAY_SEC:
                    q24.popleft()
                q24.append((ts, tot_sets))

            if h < a:
                key = (h, a)
                p1_w, p1_ss, p1_nsd = h_won, h_ss, norm_sd
                r1_1, r1_2, r2_1, r2_2 = h_r1_v, a_r1_v, h_r2_v, a_r2_v
            else:
                key = (a, h)
                p1_w, p1_ss, p1_nsd = 1.0 - h_won, a_ss, -norm_sd
                r1_1, r1_2, r2_1, r2_2 = a_r1_v, h_r1_v, a_r2_v, h_r2_v

            if key not in self.h2h_last5:
                self.h2h_last5[key] = deque(maxlen=5)
            self.h2h_last5[key].append((p1_w, p1_ss))

            is_b5 = 1 if bo == 5 else 0
            ov35_h = (1.0 if tot_sets >= 4 else 0.0) if is_b5 else 0.0
            tsets_h = float(tot_sets) if is_b5 else 0.0

            rec = self.h2h.get(key)
            if rec is None:
                self.h2h[key] = [
                    1, p1_w, p1_ss, 1.0, p1_w, p1_ss, ts, p1_w, p1_nsd,
                    is_b5, ov35_h, tsets_h,
                    r1_1 * is_b5, r1_2 * is_b5, r2_1 * is_b5, r2_2 * is_b5,
                ]
            else:
                gap_d = min(max(0.0, (ts - rec[6]) / 86400.0), 365.0)
                dec = math.exp(-gap_d / self.H2H_HALF_LIFE_DAYS)
                rec[0] += 1
                rec[1] += p1_w
                rec[2] += p1_ss
                rec[3] = rec[3] * dec + 1.0
                rec[4] = rec[4] * dec + p1_w
                rec[5] = rec[5] * dec + p1_ss
                rec[6] = ts
                rec[7] = p1_w
                rec[8] = p1_nsd
                if is_b5:
                    rec[9] += 1
                    rec[10] += ov35_h
                    rec[11] += tsets_h
                    rec[12] += r1_1
                    rec[13] += r1_2
                    rec[14] += r2_1
                    rec[15] += r2_2

    def extract(self, h: str, a: str, lg_l: str, ts: int, bo: int) -> tuple[list[float], dict]:
        lc = self.lg_cnt.get(lg_l, 0)
        l_pps = (self.lg_pps_sum[lg_l] / self.lg_pps_cnt[lg_l]) if self.lg_pps_cnt.get(lg_l, 0) >= 20 else 18.5
        l_gap = self.lg_gap_ema.get(lg_l, 80.0)
        lb5 = self.lg_bo5_stats.get(lg_l)
        if lb5:
            l_ov35 = (lb5[1] + 7.0) / (lb5[0] + 10.0)
            l_sw = (lb5[2] + 3.0) / (lb5[0] + 10.0)
        else:
            l_ov35, l_sw = 0.70, 0.30

        hour = (ts % 86400) / 3600.0 if ts > 0 else 12.0
        h_sin = math.sin(2.0 * math.pi * hour / 24.0)
        h_cos = math.cos(2.0 * math.pi * hour / 24.0)

        def _r(p):
            g = self.games_cnt.get(p, 0)
            lg_g = math.log1p(self.lg_games_cnt.get((lg_l, p), 0))
            sec_rest = max(0, ts - self.last_ts[p]) if (p in self.last_ts and ts > 0) else 172800
            days_rest = min(sec_rest / 86400.0, 60.0)
            rd = min(250.0, math.sqrt(self.rd_map.get(p, 250.0) ** 2 + 324.0 * days_rest))
            es = self.elo_slow.get(p, 1500.0)
            ef = self.elo_fast.get(p, 1500.0)
            mv = self.mov_elo.get(p, 1500.0)
            le = self.lg_elo.get((lg_l, p), 1500.0)
            tm = self.ts_mu.get(p, self.MU0)
            tsig = self.ts_sig.get(p, self.SIGMA0)
            ewr, ess = self.ema_wr.get(p, 0.5), self.ema_ss.get(p, 0.5)
            w_l = list(self.last20_w.get(p, ()))
            w20 = (sum(w_l) / len(w_l)) if w_l else 0.5
            w10 = (sum(w_l[-10:]) / min(len(w_l), 10)) if w_l else 0.5
            w5 = (sum(w_l[-5:]) / min(len(w_l), 5)) if w_l else 0.5
            w3 = (sum(w_l[-3:]) / min(len(w_l), 3)) if w_l else 0.5
            nsdq = self.last10_nsd.get(p)
            nsd10 = (sum(nsdq) / len(nsdq)) if nsdq else 0.0
            vol10 = _fast_std(nsdq) if nsdq else 0.35
            oppq = self.last10_opp.get(p)
            opp10 = (sum(oppq) / len(oppq)) if oppq else 1500.0
            resq = self.last10_res.get(p)
            res10 = (sum(resq) / len(resq)) if resq else 0.0
            swq = self.last10_sweep.get(p)
            sw10 = (sum(swq) / len(swq)) if swq else 0.20
            decq = self.last10_dec.get(p)
            dec10 = (sum(decq) / len(decq)) if decq else 0.30
            clq = self.last10_clutch.get(p)
            cl10 = (sum(clq) / len(clq)) if (clq and len(clq) >= 2) else 0.5
            ppsq = self.last10_pps.get(p)
            pps10 = (sum(ppsq) / len(ppsq)) if ppsq else l_pps
            sov = self.sov_ema.get(p, self.MU0)
            sol = self.sol_ema.get(p, self.MU0)

            fs = self.fav_stats.get(p)
            fav_wr = (fs[1] + 2.6) / (fs[0] + 4.0) if fs else 0.65
            fav_sw = (fs[2] + 1.0) / (fs[0] + 4.0) if fs else 0.25
            ds = self.dog_stats.get(p)
            dog_r1 = (ds[1] + 3.0) / (ds[0] + 4.0) if ds else 0.75
            dog_r2 = (ds[2] + 2.0) / (ds[0] + 4.0) if ds else 0.50

            sc = self.sc_counts.get(p)
            if sc is not None:
                stot = sum(sc) + self.SC_PRIOR_SUM
                probs6 = [(sc[c] + self.SC_PRIOR[c]) / stot for c in range(6)]
            else:
                probs6 = [c / self.SC_PRIOR_SUM for c in self.SC_PRIOR]

            r1_5q = self.rec_res1_5.get(p)
            r1_5 = (sum(r1_5q) / len(r1_5q)) if r1_5q else 0.85
            r2_5q = self.rec_res2_5.get(p)
            r2_5 = (sum(r2_5q) / len(r2_5q)) if r2_5q else 0.66

            if p in self.last_ts and sec_rest < self.session_gap_sec:
                sg, ssets = self.sess_games[p], self.sess_sets[p]
                swr = (self.sess_wins[p] + 0.5) / (sg + 1.0)
                sss = self.sess_ss_sum[p] / sg if sg > 0 else 0.5
                sechg, sls, sws = self.sess_elo_chg[p], self.sess_lstreak[p], self.sess_wstreak[p]
            else:
                sg, ssets, swr, sss, sechg, sls, sws = 0, 0, 0.5, 0.5, 0.0, 0, 0

            tilt = 1.0 if (sg >= 2 and sls >= 2) else 0.0
            mins = min(sec_rest / 60.0, 1440.0)
            b2b = 1.0 if sec_rest <= 2400 else 0.0
            q7 = self.ts_7d.get(p, ())
            g7d = sum(1 for x in q7 if 0 <= (ts - x) <= self.SEVEN_DAYS_SEC) if ts > 0 else len(q7)
            q24 = self.ts_24h.get(p, ())
            if ts > 0:
                g24 = sum(1 for x in q24 if 0 <= (ts - x[0]) <= self.ONE_DAY_SEC)
                s24 = sum(x[1] for x in q24 if 0 <= (ts - x[0]) <= self.ONE_DAY_SEC)
            else:
                g24 = len(q24)
                s24 = sum(x[1] for x in q24)

            return (
                g, lg_g, rd, es, ef, mv, le, tm, tsig, ewr, ess, w3, w5, w10, w20,
                nsd10, vol10, opp10, res10, sw10, dec10, cl10, pps10, sov, sol,
                fav_wr, fav_sw, dog_r1, dog_r2,
                probs6, r1_5, r2_5, sg, ssets, swr, sss, sechg, sls, sws, tilt, mins, b2b, g7d, g24, s24,
            )

        (
            h_g, h_lg_g, h_rd, h_es, h_ef, h_mv, h_le, h_tm, h_ts, h_ewr, h_ess, h_w3, h_w5, h_w10, h_w20,
            h_nsd10, h_vol10, h_opp10, h_res10, h_sw10, h_dec10, h_cl10, h_pps10, h_sov, h_sol,
            h_fav_wr, h_fav_sw, h_dog_r1, h_dog_r2,
            hp, hr1_5, hr2_5, h_sg, h_ssets, h_swr, h_sss, h_sechg, h_sls, h_sws, h_tilt, h_mins, h_b2b, h_7d, h_24g, h_24s,
        ) = _r(h)
        (
            a_g, a_lg_g, a_rd, a_es, a_ef, a_mv, a_le, a_tm, a_ts, a_ewr, a_ess, a_w3, a_w5, a_w10, a_w20,
            a_nsd10, a_vol10, a_opp10, a_res10, a_sw10, a_dec10, a_cl10, a_pps10, a_sov, a_sol,
            a_fav_wr, a_fav_sw, a_dog_r1, a_dog_r2,
            ap, ar1_5, ar2_5, a_sg, a_ssets, a_swr, a_sss, a_sechg, a_sls, a_sws, a_tilt, a_mins, a_b2b, a_7d, a_24g, a_24s,
        ) = _r(a)

        rd_denom = math.sqrt(h_rd * h_rd + a_rd * a_rd + 1000.0)
        es_diff = h_es - a_es
        es_prob = 1.0 / (1.0 + 10.0 ** (-es_diff / 400.0))
        ef_diff = h_ef - a_ef
        h_mom, a_mom = h_ef - h_es, a_ef - a_es
        mv_diff = h_mv - a_mv
        mv_set_prob = 1.0 / (1.0 + 10.0 ** (-mv_diff / 350.0))
        le_diff = h_le - a_le
        le_prob = 1.0 / (1.0 + 10.0 ** (-le_diff / 400.0))

        ts_mu_diff = h_tm - a_tm
        ts_sig_joint = math.sqrt(h_ts * h_ts + a_ts * a_ts + self.TWO_BETA_SQ)
        ts_z = ts_mu_diff / ts_sig_joint
        ts_p = _norm_cdf(ts_z)
        h_cons, a_cons = h_tm - 3.0 * h_ts, a_tm - 3.0 * a_ts

        h_res1, a_res1 = 1.0 - hp[5], 1.0 - ap[5]
        h_res2 = hp[0] + hp[1] + hp[2] + hp[3]
        a_res2 = ap[0] + ap[1] + ap[2] + ap[3]
        h_swt, a_swt = hp[0], ap[0]

        p_h_swept = 0.5 * (hp[5] + a_swt)
        p_a_swept = 0.5 * (ap[5] + h_swt)
        ana_h_p25 = max(0.01, min(0.99, 1.0 - p_h_swept))
        ana_a_p25 = max(0.01, min(0.99, 1.0 - p_a_swept))
        ana_h_p15 = max(0.01, min(0.99, 0.5 * (h_res2 + (1.0 - (ap[0] + ap[1])))))
        ana_a_p15 = max(0.01, min(0.99, 0.5 * (a_res2 + (1.0 - (hp[0] + hp[1])))))
        ana_ov35 = max(0.01, min(0.99, 1.0 - (p_h_swept + p_a_swept) * 0.85))

        if h < a:
            rec = self.h2h.get((h, a))
            q5 = self.h2h_last5.get((h, a))
            if q5:
                h2h_l5_wr = (sum(x[0] for x in q5) + 0.5) / (len(q5) + 1.0)
                h2h_l5_ss = (sum(x[1] for x in q5) + 0.5) / (len(q5) + 1.0)
            else:
                h2h_l5_wr, h2h_l5_ss = 0.5, 0.5
            if rec:
                hm = rec[0]
                h2h_wr = (rec[1] + 1.0) / (hm + 2.0)
                h2h_ss = (rec[2] + 1.0) / (hm + 2.0)
                gap_sec = max(0, ts - rec[6]) if ts > 0 else 2592000
                gap_d = min(gap_sec / 86400.0, 365.0)
                dec = math.exp(-gap_d / self.H2H_HALF_LIFE_DAYS)
                ew = rec[3] * dec
                h2h_dwr = (rec[4] * dec + 0.5) / (ew + 1.0)
                h2h_dss = (rec[5] * dec + 0.5) / (ew + 1.0)
                is_rem, rem_won, rem_nsd = (1.0, 1.0 if rec[7] > 0.5 else -1.0, rec[8]) if (0 < gap_sec <= self.REMATCH_WINDOW_SEC) else (0.0, 0.0, 0.0)
                b5n = rec[9]
                h2h_ov35 = (rec[10] + 2.1) / (b5n + 3.0)
                h2h_sets = (rec[11] + 11.7) / (b5n + 3.0)
                h2h_hr1 = (rec[12] + 2.55) / (b5n + 3.0)
                h2h_ar1 = (rec[13] + 2.55) / (b5n + 3.0)
                h2h_hr2 = (rec[14] + 1.98) / (b5n + 3.0)
                h2h_ar2 = (rec[15] + 1.98) / (b5n + 3.0)
            else:
                hm, h2h_wr, h2h_ss, h2h_dwr, h2h_dss, gap_d = 0, 0.5, 0.5, 0.5, 0.5, 365.0
                is_rem, rem_won, rem_nsd = 0.0, 0.0, 0.0
                h2h_ov35, h2h_sets, h2h_hr1, h2h_ar1, h2h_hr2, h2h_ar2 = 0.70, 3.9, 0.85, 0.85, 0.66, 0.66
        else:
            rec = self.h2h.get((a, h))
            q5 = self.h2h_last5.get((a, h))
            if q5:
                h2h_l5_wr = 1.0 - ((sum(x[0] for x in q5) + 0.5) / (len(q5) + 1.0))
                h2h_l5_ss = 1.0 - ((sum(x[1] for x in q5) + 0.5) / (len(q5) + 1.0))
            else:
                h2h_l5_wr, h2h_l5_ss = 0.5, 0.5
            if rec:
                hm = rec[0]
                h2h_wr = 1.0 - ((rec[1] + 1.0) / (hm + 2.0))
                h2h_ss = 1.0 - ((rec[2] + 1.0) / (hm + 2.0))
                gap_sec = max(0, ts - rec[6]) if ts > 0 else 2592000
                gap_d = min(gap_sec / 86400.0, 365.0)
                dec = math.exp(-gap_d / self.H2H_HALF_LIFE_DAYS)
                ew = rec[3] * dec
                h2h_dwr = 1.0 - ((rec[4] * dec + 0.5) / (ew + 1.0))
                h2h_dss = 1.0 - ((rec[5] * dec + 0.5) / (ew + 1.0))
                is_rem, rem_won, rem_nsd = (1.0, -1.0 if rec[7] > 0.5 else 1.0, -rec[8]) if (0 < gap_sec <= self.REMATCH_WINDOW_SEC) else (0.0, 0.0, 0.0)
                b5n = rec[9]
                h2h_ov35 = (rec[10] + 2.1) / (b5n + 3.0)
                h2h_sets = (rec[11] + 11.7) / (b5n + 3.0)
                h2h_hr1 = (rec[13] + 2.55) / (b5n + 3.0)
                h2h_ar1 = (rec[12] + 2.55) / (b5n + 3.0)
                h2h_hr2 = (rec[15] + 1.98) / (b5n + 3.0)
                h2h_ar2 = (rec[14] + 1.98) / (b5n + 3.0)
            else:
                hm, h2h_wr, h2h_ss, h2h_dwr, h2h_dss, gap_d = 0, 0.5, 0.5, 0.5, 0.5, 365.0
                is_rem, rem_won, rem_nsd = 0.0, 0.0, 0.0
                h2h_ov35, h2h_sets, h2h_hr1, h2h_ar1, h2h_hr2, h2h_ar2 = 0.70, 3.9, 0.85, 0.85, 0.66, 0.66

        h2h_surp = (h2h_dwr - es_prob) * min(hm / 5.0, 1.0)

        row_195 = [
            # 1. SYM_FEATURES (27)
            math.log1p(lc), l_pps, l_gap,
            l_ov35, l_sw,
            h_rd + a_rd, h_vol10 + a_vol10, ts_sig_joint,
            abs(es_diff), abs(mv_diff), abs(ts_mu_diff),
            min(h_res1, a_res1), min(h_res2, a_res2), max(h_swt, a_swt),
            min(hr1_5, ar1_5), min(hr2_5, ar2_5),
            math.log1p(hm), gap_d, h2h_ov35, h2h_sets,
            is_rem, 0.5 * (h_pps10 + a_pps10), h_sin, h_cos, ana_ov35,
            min(h_lg_g, a_lg_g), max(h_24s, a_24s),
            # 2. PAIR_FEATURES (59 pairs = 118)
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
            # 3. NEG_FEATURES (40)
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
            # 4. COMP_FEATURES (10)
            es_prob, mv_set_prob, le_prob, ts_p,
            h2h_wr, h2h_ss, h2h_dwr, h2h_dss,
            h2h_l5_wr, h2h_l5_ss,
        ]
        assert len(row_195) == len(TT_FEATURES_V19)

        meta = {
            "engine": "V19",
            "league_norm": lg_l,
            "is_sharp_league": lg_l in SHARP_LEAGUES,
            "is_blacklisted": lg_l in BLACKLIST_LEAGUES,
            "is_bo7": 1 if bo == 7 else 0,
            "v19_mode": "Bo7-Markov" if bo == 7 else "Bo5-FullTTA",
            "h_elo": round(h_es, 0),
            "a_elo": round(a_es, 0),
            "h_ts_mu": round(h_tm, 2),
            "a_ts_mu": round(a_tm, 2),
            "h_resist2": round(h_res2 * 100.0, 1),
            "a_resist2": round(a_res2 * 100.0, 1),
            "h_games": int(h_g),
            "a_games": int(a_g),
            "rd_sum": round(h_rd + a_rd, 1),
            "h_today_games": int(h_sg),
            "a_today_games": int(a_sg),
            "h_loss_streak": int(h_sls),
            "a_loss_streak": int(a_sls),
            "h2h_meetings": int(hm),
            "h2h_h_wr": round(h2h_wr * 100.0, 1),
            "avg_vol": round(0.5 * (h_vol10 + a_vol10), 3),
        }
        return row_195, meta


# =====================================================================
# MODEL BUNDLE CACHE & FAST TTA BATCH INFERENCE
# =====================================================================
def reload_v19_state():
    _CACHE.pop("state", None)
    _CACHE.pop("max_csv_ts", None)


def _feed_dataframe_to_state(st: UnifiedV19State, df: pd.DataFrame):
    ts_arr = df["Timestamp"].values.astype(np.int64)
    bo_arr = df["BestOf"].values.astype(np.int32)
    lg_arr = df["League"].astype(str).str.strip().str.lower().values
    h_arr = df["HomeTeam"].astype(str).map(norm_name).values
    a_arr = df["AwayTeam"].astype(str).map(norm_name).values
    hs_arr = df["HomeSets"].values.astype(np.int32)
    as_arr = df["AwaySets"].values.astype(np.int32)
    pts_arr = df["TotalPts"].fillna(0.0).values.astype(np.float32)

    n, i = len(df), 0
    while i < n:
        ts = int(ts_arr[i])
        j = i + 1
        while j < n and ts_arr[j] == ts:
            j += 1
        st.update_batch([
            (h_arr[k], a_arr[k], lg_arr[k], ts, int(bo_arr[k]), int(hs_arr[k]), int(as_arr[k]), float(pts_arr[k]))
            for k in range(i, j)
        ])
        i = j


def _load_bundle(load_state: bool = True) -> dict:
    if "v19" not in _CACHE:
        if not os.path.exists(V19_PATH):
            raise FileNotFoundError(f"Missing {V19_PATH}. Run train_v19_tt.py first.")
        v19 = joblib.load(V19_PATH)
        lg_vocab_l = {norm_league(k).lower(): v for k, v in v19["lg_vocab"].items()}
        grp_vocab_l = {norm_league(k).lower(): v for k, v in v19["grp_vocab"].items()}
        known_lg = list(set(lg_vocab_l.keys()) | SHARP_LEAGUES | BLACKLIST_LEAGUES)

        nn_model, device = None, None
        if HAS_TORCH and v19.get("nn_art") is not None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            na = v19["nn_art"]
            nn_model = PeriodicDCNResNetV19(na["n_num"], na["n_lg"], na["n_grp"], hidden=320).to(device)
            nn_model.load_state_dict({k: v.to(device) for k, v in na["state_dict"].items()})
            nn_model.eval()

        _CACHE["v19"] = v19
        _CACHE["lg_vocab_l"] = lg_vocab_l
        _CACHE["grp_vocab_l"] = grp_vocab_l
        _CACHE["known_lg"] = known_lg
        _CACHE["nn_model"] = nn_model
        _CACHE["device"] = device

    if load_state and "state" not in _CACHE:
        df = load_tt_dataset()
        st = UnifiedV19State()
        _feed_dataframe_to_state(st, df)
        _CACHE["state"] = st
        _CACHE["max_csv_ts"] = int(df["Timestamp"].max()) if len(df) else 0
    return _CACHE


def _v19_orientation_forward(bundle: dict, X_num: np.ndarray, lg: np.ndarray, grp: np.ndarray):
    art = bundle["v19"]
    nn_model, device = bundle["nn_model"], bundle["device"]
    X_tree, X_xgb = _build_tree_frames(X_num, lg, grp, art["n_lg"], art["n_grp"])
    X_q = art["qt"].transform(X_num).astype(np.float32)
    X_ctx = X_q[:, CTX_IDX]

    if nn_model is not None:
        nn_bin, nn_sc, nn_sp = _nn_predict(nn_model, X_q, lg, grp, device)
    else:
        n = len(X_num)
        nn_bin = np.full((n, 4), 0.5, dtype=np.float32)
        nn_sc = np.full((n, 6), 1.0 / 6.0, dtype=np.float32)
        nn_sp = np.full(n, 0.5, dtype=np.float32)

    sc_lgb = art["sc_engine"]["lgb"].predict_proba(X_tree)
    sc_cat = art["sc_engine"]["cat"].predict_proba(X_tree)

    sp_eng = art["sp_engine"]
    sp_cols = [
        np.clip(sp_eng["lgb"].predict(X_tree), 0.04, 0.96),
        np.clip(sp_eng["cat"].predict(X_tree), 0.04, 0.96),
        np.clip(sp_eng["xgb"].predict(X_xgb), 0.04, 0.96),
    ]
    if nn_model is not None:
        sp_cols.append(np.clip(nn_sp, 0.04, 0.96))
    p_set = np.clip(sp_eng["blender"].predict(np.column_stack(sp_cols)), 0.04, 0.96)
    p_set_std = np.std(np.column_stack(sp_cols), axis=1)
    mk_map = bo5_markov_canonical(p_set)

    probs, stds = {}, {}
    for idx, t_name in enumerate(CANONICAL_TARGETS):
        b = art["markets"][t_name]
        p_lgb = b["lgb"].predict_proba(X_tree)[:, 1]
        p_cat = b["cat"].predict_proba(X_tree)[:, 1]
        p_xgb = b["xgb"].predict_proba(X_xgb)[:, 1]
        p_lr = b["lr"].predict_proba(X_q)[:, 1]
        p_mk = mk_map[t_name]
        p_sc_lgb = sc_lgb[:, SCORELINE_MAP[t_name]].sum(axis=1)
        p_sc_cat = sc_cat[:, SCORELINE_MAP[t_name]].sum(axis=1)

        if nn_model is not None:
            p_nn_b = nn_bin[:, idx]
            p_nn_s = nn_sc[:, SCORELINE_MAP[t_name]].sum(axis=1)
            stack = np.column_stack([p_lgb, p_cat, p_xgb, p_sc_lgb, p_sc_cat, p_nn_b, p_nn_s, p_lr, p_mk])
            std_arr = np.std(np.column_stack([p_lgb, p_cat, p_xgb, p_sc_lgb, p_sc_cat, p_nn_b, p_mk]), axis=1)
        else:
            stack = np.column_stack([p_lgb, p_cat, p_xgb, p_sc_lgb, p_sc_cat, p_lr, p_mk])
            std_arr = np.std(np.column_stack([p_lgb, p_cat, p_xgb, p_sc_lgb, p_sc_cat, p_mk]), axis=1)

        mf = _meta_features(stack, X_ctx)
        p_meta_lr = b["meta_lr"].predict_proba(mf)[:, 1]
        p_meta_lgb = b["meta_lgb"].predict_proba(mf)[:, 1]
        probs[t_name] = 0.65 * p_meta_lr + 0.35 * p_meta_lgb
        stds[t_name] = std_arr
    return probs, stds, p_set, p_set_std


def predict_v19_batch(
    X_num: np.ndarray,
    lg_ids: np.ndarray,
    grp_ids: np.ndarray,
    is_bo7: np.ndarray,
    bundle: dict,
):
    X_clean = np.nan_to_num(X_num.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_mir = mirror_features_v19(X_clean)

    p_dir, s_dir, sp_dir, sp_std_dir = _v19_orientation_forward(bundle, X_clean, lg_ids, grp_ids)
    p_swp, s_swp, sp_swp, sp_std_swp = _v19_orientation_forward(bundle, X_mir, lg_ids, grp_ids)

    p_set_sym = 0.5 * (sp_dir + (1.0 - sp_swp))
    sp_std_sym = 0.5 * (sp_std_dir + sp_std_swp)

    h_ml = 0.5 * (p_dir["ML"] + (1.0 - p_swp["ML"]))
    a_ml = 1.0 - h_ml
    h_p15 = np.maximum(p_dir["+1.5 Sets"], h_ml)
    a_p15 = np.maximum(p_swp["+1.5 Sets"], a_ml)
    h_m15, a_m15 = 1.0 - a_p15, 1.0 - h_p15
    h_p25 = np.maximum(p_dir["+2.5 Sets"], h_p15)
    a_p25 = np.maximum(p_swp["+2.5 Sets"], a_p15)
    ov35 = 0.5 * (p_dir["Over 3.5 Sets"] + p_swp["Over 3.5 Sets"])
    un35 = 1.0 - ov35

    bo5_probs = {
        "Home ML": h_ml, "Away ML": a_ml,
        "Home -1.5 Sets": h_m15, "Away -1.5 Sets": a_m15,
        "Home +1.5 Sets": h_p15, "Away +1.5 Sets": a_p15,
        "Home +2.5 Sets": h_p25, "Away +2.5 Sets": a_p25,
        "Over 3.5 Sets": ov35, "Under 3.5 Sets": un35,
    }
    ml_std = 0.5 * (s_dir["ML"] + s_swp["ML"])
    ov_std = 0.5 * (s_dir["Over 3.5 Sets"] + s_swp["Over 3.5 Sets"])
    bo5_stds = {
        "Home ML": ml_std, "Away ML": ml_std,
        "Home -1.5 Sets": s_swp["+1.5 Sets"], "Away -1.5 Sets": s_dir["+1.5 Sets"],
        "Home +1.5 Sets": s_dir["+1.5 Sets"], "Away +1.5 Sets": s_swp["+1.5 Sets"],
        "Home +2.5 Sets": s_dir["+2.5 Sets"], "Away +2.5 Sets": s_swp["+2.5 Sets"],
        "Over 3.5 Sets": ov_std, "Under 3.5 Sets": ov_std,
    }

    bo7_mask = is_bo7 > 0.5
    if bo7_mask.any():
        bo7_probs = _bo7_markov_probs(p_set_sym)
        for k in bo5_probs:
            bo5_probs[k] = np.where(bo7_mask, bo7_probs[k], bo5_probs[k])
            bo5_stds[k] = np.where(bo7_mask, sp_std_sym, bo5_stds[k])

    return bo5_probs, bo5_stds, p_set_sym


def _pack_v19_output(probs: dict, stds: dict, p_set_sym: np.ndarray, meta: dict, idx: int = 0) -> dict:
    markets = []
    for t_name, m_cat, out_lbl, u_key in V19_TARGETS_MAP:
        pv = float(probs[t_name][idx])
        sv = float(stds[t_name][idx])
        markets.append({
            "market": m_cat,
            "outcome": out_lbl,
            "u_key": u_key,
            "prob_pct": round(pv * 100.0, 2),
            "v19_prob": round(pv * 100.0, 2),
            "v19_std": round(sv, 4),
            "fair_odds": round(1.0 / max(min(pv, 0.992), 0.01), 3),
        })
    meta_out = dict(meta)
    meta_out["home_set_pct"] = round(float(p_set_sym[idx]) * 100.0, 1)
    return {"markets": markets, "meta": meta_out}


def run_v19_engine(match_data: dict) -> dict:
    bundle = _load_bundle(load_state=True)
    st = bundle["state"]
    lg_l = normalize_league_v19(match_data.get("league", "UNKNOWN"), bundle["known_lg"])
    grp_l = league_group(lg_l)
    bo = _resolve_best_of(match_data)
    h = norm_name(match_data["home_team"])
    a = norm_name(match_data["away_team"])
    ts = int(match_data.get("start_ts") or 0)

    row_195, meta = st.extract(h, a, lg_l, ts, bo)
    X_num = np.asarray([row_195], dtype=np.float32)
    lg_id = np.asarray([bundle["lg_vocab_l"].get(lg_l, 0)], dtype=np.int64)
    grp_id = np.asarray([bundle["grp_vocab_l"].get(grp_l, 0)], dtype=np.int64)
    bo7 = np.asarray([1.0 if bo == 7 else 0.0], dtype=np.float32)

    probs, stds, p_set_sym = predict_v19_batch(X_num, lg_id, grp_id, bo7, bundle)
    return _pack_v19_output(probs, stds, p_set_sym, meta, idx=0)