"""
Lightweight V16 Deep Multi-Task Inference Engine (LGB + CatBoost + XGB + ResNet + LogReg + Markov)
Uses data/v16_state.joblib (103 TT_FEATURES_V3).
"""
from __future__ import annotations

import math
import os
from collections import deque
import joblib
import numpy as np
import pandas as pd

from features_tt_v3 import TT_FEATURES_V3

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

MODEL_PATH = os.path.join("models", "v16_tt_deep_master.joblib")
DEFAULT_DB_PATH = "tt_option_b_sniper.db"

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
    "nn_model": None,
    "state": None,
    "max_csv_ts": 0,
}

if HAS_TORCH:
    class _ResBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.25):
            super().__init__()
            self.block = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(dim, dim),
                nn.Dropout(dropout * 0.6),
            )

        def forward(self, x):
            return x + self.block(x)

    class TabularResNetMultiTask(nn.Module):
        def __init__(self, n_num: int, n_leagues: int, emb_dim: int = 16, hidden: int = 256, n_blocks: int = 3):
            super().__init__()
            self.emb = nn.Embedding(n_leagues, emb_dim)
            self.in_proj = nn.Sequential(
                nn.Linear(n_num + emb_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(0.20),
            )
            self.blocks = nn.ModuleList([_ResBlock(hidden, dropout=0.25) for _ in range(n_blocks)])
            self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 9))

        def forward(self, x_num, x_lg):
            h = torch.cat([x_num, self.emb(x_lg)], dim=1)
            h = self.in_proj(h)
            for blk in self.blocks:
                h = blk(h)
            return self.head(h)


def _fast_std(seq) -> float:
    n = len(seq)
    if n < 2:
        return 0.35
    mean = sum(seq) / n
    return math.sqrt(sum((x - mean) * (x - mean) for x in seq) / n)


def _beta_features(prob_mat: np.ndarray) -> np.ndarray:
    p = np.clip(prob_mat, 1e-4, 1.0 - 1e-4)
    return np.hstack([np.log(p), -np.log(1.0 - p)])


def _tt_markov_probs_v16(p_set: float, is_bo7: int) -> dict[str, float]:
    p = float(np.clip(p_set, 0.04, 0.96))
    q = 1.0 - p
    if is_bo7 == 1:
        h_ml = (p ** 4) * (1.0 + 4.0 * q + 10.0 * (q ** 2) + 20.0 * (q ** 3))
        a_ml = 1.0 - h_ml
        h_m15 = (p ** 4) * (1.0 + 4.0 * q + 10.0 * (q ** 2))
        a_m15 = (q ** 4) * (1.0 + 4.0 * p + 10.0 * (p ** 2))
        h_p15, a_p15 = 1.0 - a_m15, 1.0 - h_m15
        h_p25 = h_p15 + 10.0 * (p ** 2) * (q ** 4)
        a_p25 = a_p15 + 10.0 * (q ** 2) * (p ** 4)
    else:
        h_ml = (p ** 3) * (1.0 + 3.0 * q + 6.0 * (q ** 2))
        a_ml = 1.0 - h_ml
        h_m15 = (p ** 3) * (1.0 + 3.0 * q)
        a_m15 = (q ** 3) * (1.0 + 3.0 * p)
        h_p15, a_p15 = 1.0 - a_m15, 1.0 - h_m15
        h_p25, a_p25 = 1.0 - (q ** 3), 1.0 - (p ** 3)
    return {
        "Home ML": h_ml, "Away ML": a_ml,
        "Home -1.5 Sets": h_m15, "Away -1.5 Sets": a_m15,
        "Home +1.5 Sets": h_p15, "Away +1.5 Sets": a_p15,
        "Home +2.5 Sets": h_p25, "Away +2.5 Sets": a_p25,
    }


def _load_bundle():
    if _CACHE["bundle"] is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Missing {MODEL_PATH}. Copy v16_tt_deep_master.joblib into models/.")
        b = joblib.load(MODEL_PATH)
        _CACHE["bundle"] = b
        nn_art = b.get("nn_art") or {}
        if HAS_TORCH and nn_art.get("backend") == "torch_resnet":
            cfg = nn_art["config"]
            mdl = TabularResNetMultiTask(
                cfg["n_num"], cfg["n_leagues"],
                emb_dim=cfg["emb_dim"], hidden=cfg["hidden"], n_blocks=cfg["n_blocks"],
            )
            mdl.load_state_dict(nn_art["state_dict"])
            mdl.eval()
            _CACHE["nn_model"] = mdl
    return _CACHE["bundle"]


def _feed_dataframe_to_state(st: dict, df: pd.DataFrame, session_gap_sec: int = 14400):
    """Replays finished matches into v16_state (exact features_tt_v3.py update logic)."""
    if df is None or df.empty:
        return
    elo_slow, elo_fast, mov_elo, lg_elo = st["elo_slow"], st["elo_fast"], st["mov_elo"], st["lg_elo"]
    rd_map, games_cnt = st["rd_map"], st["games_cnt"]
    ema_wr, ema_ss = st["ema_wr"], st["ema_ss"]
    last20_w = st["last20_w"]
    last10_nsd, last10_opp, last10_res = st["last10_nsd"], st["last10_opp"], st["last10_res"]
    last10_sweep, last10_dec, last10_clutch, last10_pps = st["last10_sweep"], st["last10_dec"], st["last10_clutch"], st["last10_pps"]
    last_ts = st["last_ts"]
    sess_games, sess_sets, sess_ss_sum, sess_elo_chg, sess_lstreak = st["sess_games"], st["sess_sets"], st["sess_ss_sum"], st["sess_elo_chg"], st["sess_lstreak"]
    ts_7d = st["ts_7d"]
    h2h = st["h2h"]
    lg_cnt, lg_pps_sum, lg_pps_cnt, lg_gap_ema = st["lg_cnt"], st["lg_pps_sum"], st["lg_pps_cnt"], st["lg_gap_ema"]

    EMA_ALPHA = 0.25
    H2H_HALF_LIFE_DAYS = 60.0

    for row in df.itertuples(index=False):
        h = str(getattr(row, "HomeTeam", "") or "").strip()
        a = str(getattr(row, "AwayTeam", "") or "").strip()
        lg = str(getattr(row, "League", "UNKNOWN") or "UNKNOWN").strip()
        ts = int(getattr(row, "Timestamp", 0) or 0)
        hs = int(getattr(row, "HomeSets", 0) or 0)
        as_ = int(getattr(row, "AwaySets", 0) or 0)
        bo = int(getattr(row, "BestOf", 7 if max(hs, as_) >= 4 else 5) or 5)
        tot_pts = float(getattr(row, "TotalPts", 0.0) or 0.0)
        tot_sets = hs + as_
        if not h or not a or h == a or hs == as_ or tot_sets < 3:
            continue

        sets_to_win = 4.0 if bo == 7 else 3.0
        h_sec_rest = max(0, ts - last_ts[h]) if h in last_ts else 172800
        a_sec_rest = max(0, ts - last_ts[a]) if a in last_ts else 172800
        h_rd = min(250.0, math.sqrt(rd_map.get(h, 250.0) ** 2 + 324.0 * min(h_sec_rest / 86400.0, 60.0)))
        a_rd = min(250.0, math.sqrt(rd_map.get(a, 250.0) ** 2 + 324.0 * min(a_sec_rest / 86400.0, 60.0)))

        h_es, a_es = elo_slow.get(h, 1500.0), elo_slow.get(a, 1500.0)
        es_diff = h_es - a_es
        es_prob = 1.0 / (1.0 + 10.0 ** (-es_diff / 400.0))
        h_ef, a_ef = elo_fast.get(h, 1500.0), elo_fast.get(a, 1500.0)
        ef_prob = 1.0 / (1.0 + 10.0 ** (-(h_ef - a_ef) / 400.0))
        h_mv, a_mv = mov_elo.get(h, 1500.0), mov_elo.get(a, 1500.0)
        mv_set_prob = 1.0 / (1.0 + 10.0 ** (-(h_mv - a_mv) / 350.0))
        h_le, a_le = lg_elo.get((lg, h), 1500.0), lg_elo.get((lg, a), 1500.0)
        le_prob = 1.0 / (1.0 + 10.0 ** (-(h_le - a_le) / 400.0))

        h_won = 1.0 if hs > as_ else 0.0
        h_ss = hs / tot_sets
        a_ss = 1.0 - h_ss
        norm_sd = (hs - as_) / sets_to_win
        h_sweep = 1.0 if (hs > as_ and as_ == 0) else 0.0
        a_sweep = 1.0 if (as_ > hs and hs == 0) else 0.0
        is_decider = 1.0 if (tot_sets == (7 if bo == 7 else 5)) else 0.0
        set_res = h_ss - mv_set_prob

        k_slow_h, k_slow_a = 10.0 + 14.0 * (h_rd / 250.0), 10.0 + 14.0 * (a_rd / 250.0)
        k_mov_h, k_mov_a = 20.0 + 24.0 * (h_rd / 250.0), 20.0 + 24.0 * (a_rd / 250.0)

        delta_slow_h, delta_slow_a = k_slow_h * (h_won - es_prob), -k_slow_a * (h_won - es_prob)
        elo_slow[h], elo_slow[a] = h_es + delta_slow_h, a_es + delta_slow_a
        delta_fast = 40.0 * (h_won - ef_prob)
        elo_fast[h], elo_fast[a] = h_ef + delta_fast, a_ef - delta_fast
        mov_elo[h], mov_elo[a] = h_mv + k_mov_h * set_res, a_mv - k_mov_a * set_res
        delta_lg = 24.0 * (h_won - le_prob)
        lg_elo[(lg, h)], lg_elo[(lg, a)] = h_le + delta_lg, a_le - delta_lg

        rd_map[h], rd_map[a] = max(35.0, h_rd * 0.94), max(35.0, a_rd * 0.94)
        games_cnt[h] = games_cnt.get(h, 0) + 1
        games_cnt[a] = games_cnt.get(a, 0) + 1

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

        last20_w[h].append(h_won); last20_w[a].append(1.0 - h_won)
        last10_nsd[h].append(norm_sd); last10_nsd[a].append(-norm_sd)
        last10_opp[h].append(a_es); last10_opp[a].append(h_es)
        last10_res[h].append(set_res); last10_res[a].append(-set_res)
        last10_sweep[h].append(h_sweep); last10_sweep[a].append(a_sweep)
        last10_dec[h].append(is_decider); last10_dec[a].append(is_decider)
        if is_decider > 0.5:
            last10_clutch[h].append(h_won); last10_clutch[a].append(1.0 - h_won)

        if tot_pts > 20.0:
            pps = tot_pts / tot_sets
            last10_pps[h].append(pps); last10_pps[a].append(pps)
            lg_pps_sum[lg] = lg_pps_sum.get(lg, 0.0) + pps
            lg_pps_cnt[lg] = lg_pps_cnt.get(lg, 0) + 1
        lg_cnt[lg] = lg_cnt.get(lg, 0) + 1
        lg_gap_ema[lg] = 0.98 * lg_gap_ema.get(lg, 80.0) + 0.02 * abs(es_diff)

        for p, won_p, ss_p, echg_p, sec_gap in (
            (h, h_won, h_ss, delta_slow_h, h_sec_rest),
            (a, 1.0 - h_won, a_ss, delta_slow_a, a_sec_rest),
        ):
            if p not in last_ts or sec_gap >= session_gap_sec:
                sess_games[p], sess_sets[p], sess_ss_sum[p], sess_elo_chg[p] = 1, tot_sets, ss_p, echg_p
                sess_lstreak[p] = 0 if won_p > 0.5 else 1
            else:
                sess_games[p] += 1; sess_sets[p] += tot_sets; sess_ss_sum[p] += ss_p; sess_elo_chg[p] += echg_p
                sess_lstreak[p] = 0 if won_p > 0.5 else (sess_lstreak[p] + 1)
            last_ts[p] = ts
            ts_7d[p].append(ts)

        if h < a:
            key, p1_w, p1_ss, p1_nsd = (h, a), h_won, h_ss, norm_sd
        else:
            key, p1_w, p1_ss, p1_nsd = (a, h), 1.0 - h_won, a_ss, -norm_sd

        if key not in h2h:
            h2h[key] = [1, p1_w, p1_ss, 1.0, p1_w, p1_ss, ts, p1_w, p1_nsd]
        else:
            rec = h2h[key]
            gap_d = min(max(0.0, (ts - rec[6]) / 86400.0), 365.0)
            dec = math.exp(-gap_d / H2H_HALF_LIFE_DAYS)
            rec[0] += 1; rec[1] += p1_w; rec[2] += p1_ss
            rec[3] = rec[3] * dec + 1.0; rec[4] = rec[4] * dec + p1_w; rec[5] = rec[5] * dec + p1_ss
            rec[6] = ts; rec[7] = p1_w; rec[8] = p1_nsd


def _extract_v16_vec(st: dict, match: dict, session_gap_sec: int = 14400) -> np.ndarray:
    h = str(match.get("home_team") or "").strip()
    a = str(match.get("away_team") or "").strip()
    lg = str(match.get("league") or "UNKNOWN").strip()
    ts = int(match.get("start_ts") or 0)
    is_bo7 = 1.0 if int(match.get("best_of") or 5) == 7 else 0.0

    elo_slow, elo_fast, mov_elo, lg_elo = st["elo_slow"], st["elo_fast"], st["mov_elo"], st["lg_elo"]
    rd_map, games_cnt = st["rd_map"], st["games_cnt"]
    ema_wr, ema_ss = st["ema_wr"], st["ema_ss"]
    last20_w = st["last20_w"]
    last10_nsd, last10_opp, last10_res = st["last10_nsd"], st["last10_opp"], st["last10_res"]
    last10_sweep, last10_dec, last10_clutch, last10_pps = st["last10_sweep"], st["last10_dec"], st["last10_clutch"], st["last10_pps"]
    last_ts = st["last_ts"]
    sess_games, sess_sets, sess_ss_sum, sess_elo_chg, sess_lstreak = st["sess_games"], st["sess_sets"], st["sess_ss_sum"], st["sess_elo_chg"], st["sess_lstreak"]
    ts_7d = st["ts_7d"]
    h2h = st["h2h"]
    lg_cnt, lg_pps_sum, lg_pps_cnt, lg_gap_ema = st["lg_cnt"], st["lg_pps_sum"], st["lg_pps_cnt"], st["lg_gap_ema"]

    h_g, a_g = games_cnt.get(h, 0), games_cnt.get(a, 0)
    h_sec_rest = max(0, ts - last_ts[h]) if h in last_ts else 172800
    a_sec_rest = max(0, ts - last_ts[a]) if a in last_ts else 172800
    h_rd = min(250.0, math.sqrt(rd_map.get(h, 250.0) ** 2 + 324.0 * min(h_sec_rest / 86400.0, 60.0)))
    a_rd = min(250.0, math.sqrt(rd_map.get(a, 250.0) ** 2 + 324.0 * min(a_sec_rest / 86400.0, 60.0)))
    rd_denom = math.sqrt(h_rd * h_rd + a_rd * a_rd + 1000.0)

    h_es, a_es = elo_slow.get(h, 1500.0), elo_slow.get(a, 1500.0)
    es_diff = h_es - a_es
    es_prob = 1.0 / (1.0 + 10.0 ** (-es_diff / 400.0))
    elo_z = es_diff / rd_denom

    h_ef, a_ef = elo_fast.get(h, 1500.0), elo_fast.get(a, 1500.0)
    ef_diff = h_ef - a_ef
    h_mv, a_mv = mov_elo.get(h, 1500.0), mov_elo.get(a, 1500.0)
    mv_diff = h_mv - a_mv
    mv_set_prob = 1.0 / (1.0 + 10.0 ** (-mv_diff / 350.0))
    mov_z = mv_diff / rd_denom

    h_le, a_le = lg_elo.get((lg, h), 1500.0), lg_elo.get((lg, a), 1500.0)
    le_diff = h_le - a_le
    le_prob = 1.0 / (1.0 + 10.0 ** (-le_diff / 400.0))

    SEVEN_DAYS_SEC = 604800
    h_7d = sum(1 for t0 in ts_7d.get(h, ()) if (ts - t0) <= SEVEN_DAYS_SEC)
    a_7d = sum(1 for t0 in ts_7d.get(a, ()) if (ts - t0) <= SEVEN_DAYS_SEC)

    lc = lg_cnt.get(lg, 0)
    l_pps = (lg_pps_sum[lg] / lg_pps_cnt[lg]) if lg_pps_cnt.get(lg, 0) >= 20 else 18.5
    l_gap = lg_gap_ema.get(lg, 80.0)
    h_mom, a_mom = h_ef - h_es, a_ef - a_es

    hw_list, aw_list = list(last20_w.get(h, ())), list(last20_w.get(a, ()))
    h_w20 = (sum(hw_list) / len(hw_list)) if hw_list else 0.5
    a_w20 = (sum(aw_list) / len(aw_list)) if aw_list else 0.5
    h_w10 = (sum(hw_list[-10:]) / min(len(hw_list), 10)) if hw_list else 0.5
    a_w10 = (sum(aw_list[-10:]) / min(len(aw_list), 10)) if aw_list else 0.5
    h_w3 = (sum(hw_list[-3:]) / min(len(hw_list), 3)) if hw_list else 0.5
    a_w3 = (sum(aw_list[-3:]) / min(len(aw_list), 3)) if aw_list else 0.5

    hnsd_q, ansd_q = last10_nsd.get(h, ()), last10_nsd.get(a, ())
    h_nsd10 = (sum(hnsd_q) / len(hnsd_q)) if hnsd_q else 0.0
    a_nsd10 = (sum(ansd_q) / len(ansd_q)) if ansd_q else 0.0
    h_vol10, a_vol10 = _fast_std(hnsd_q), _fast_std(ansd_q)

    hopp_q, aopp_q = last10_opp.get(h, ()), last10_opp.get(a, ())
    h_opp10 = (sum(hopp_q) / len(hopp_q)) if hopp_q else 1500.0
    a_opp10 = (sum(aopp_q) / len(aopp_q)) if aopp_q else 1500.0

    hres_q, ares_q = last10_res.get(h, ()), last10_res.get(a, ())
    h_res10 = (sum(hres_q) / len(hres_q)) if hres_q else 0.0
    a_res10 = (sum(ares_q) / len(ares_q)) if ares_q else 0.0

    hsw_q, asw_q = last10_sweep.get(h, ()), last10_sweep.get(a, ())
    h_sw10 = (sum(hsw_q) / len(hsw_q)) if hsw_q else 0.2
    a_sw10 = (sum(asw_q) / len(asw_q)) if asw_q else 0.2

    hdec_q, adec_q = last10_dec.get(h, ()), last10_dec.get(a, ())
    h_dec10 = (sum(hdec_q) / len(hdec_q)) if hdec_q else 0.3
    a_dec10 = (sum(adec_q) / len(adec_q)) if adec_q else 0.3

    hcl_q, acl_q = last10_clutch.get(h, ()), last10_clutch.get(a, ())
    h_cl10 = (sum(hcl_q) / len(hcl_q)) if len(hcl_q) >= 2 else 0.5
    a_cl10 = (sum(acl_q) / len(acl_q)) if len(acl_q) >= 2 else 0.5

    hpps_q, apps_q = last10_pps.get(h, ()), last10_pps.get(a, ())
    h_pps10 = (sum(hpps_q) / len(hpps_q)) if hpps_q else l_pps
    a_pps10 = (sum(apps_q) / len(apps_q)) if apps_q else l_pps

    h_ewr, a_ewr = ema_wr.get(h, 0.5), ema_wr.get(a, 0.5)
    h_ess, a_ess = ema_ss.get(h, 0.5), ema_ss.get(a, 0.5)

    if h in last_ts and h_sec_rest < session_gap_sec:
        h_sg, h_ssets = sess_games.get(h, 0), sess_sets.get(h, 0)
        h_sss = sess_ss_sum.get(h, 0.0) / h_sg if h_sg > 0 else 0.5
        h_sechg, h_sls = sess_elo_chg.get(h, 0.0), sess_lstreak.get(h, 0)
    else:
        h_sg, h_ssets, h_sss, h_sechg, h_sls = 0, 0, 0.5, 0.0, 0

    if a in last_ts and a_sec_rest < session_gap_sec:
        a_sg, a_ssets = sess_games.get(a, 0), sess_sets.get(a, 0)
        a_sss = sess_ss_sum.get(a, 0.0) / a_sg if a_sg > 0 else 0.5
        a_sechg, a_sls = sess_elo_chg.get(a, 0.0), sess_lstreak.get(a, 0)
    else:
        a_sg, a_ssets, a_sss, a_sechg, a_sls = 0, 0, 0.5, 0.0, 0

    h_tilt = 1.0 if (h_sg >= 2 and h_sls >= 2) else 0.0
    a_tilt = 1.0 if (a_sg >= 2 and a_sls >= 2) else 0.0
    h_mins, a_mins = min(h_sec_rest / 60.0, 1440.0), min(a_sec_rest / 60.0, 1440.0)
    h_b2b, a_b2b = (1.0 if h_sec_rest <= 2400 else 0.0), (1.0 if a_sec_rest <= 2400 else 0.0)

    H2H_HALF_LIFE_DAYS = 60.0
    REMATCH_WINDOW_SEC = 43200
    if h < a:
        rec = h2h.get((h, a))
        if rec:
            hm = rec[0]
            h2h_wr, h2h_ss = (rec[1] + 1.0) / (hm + 2.0), (rec[2] + 1.0) / (hm + 2.0)
            gap_sec = max(0, ts - rec[6])
            gap_d = min(gap_sec / 86400.0, 365.0)
            dec = math.exp(-gap_d / H2H_HALF_LIFE_DAYS)
            ew = rec[3] * dec
            h2h_dwr, h2h_dss = (rec[4] * dec + 0.5) / (ew + 1.0), (rec[5] * dec + 0.5) / (ew + 1.0)
            is_rematch, rem_won, rem_nsd = (1.0, (1.0 if rec[7] > 0.5 else -1.0), rec[8]) if (0 < gap_sec <= REMATCH_WINDOW_SEC) else (0.0, 0.0, 0.0)
        else:
            hm, h2h_wr, h2h_ss, h2h_dwr, h2h_dss, gap_d = 0, 0.5, 0.5, 0.5, 0.5, 365.0
            is_rematch, rem_won, rem_nsd = 0.0, 0.0, 0.0
    else:
        rec = h2h.get((a, h))
        if rec:
            hm = rec[0]
            h2h_wr, h2h_ss = 1.0 - ((rec[1] + 1.0) / (hm + 2.0)), 1.0 - ((rec[2] + 1.0) / (hm + 2.0))
            gap_sec = max(0, ts - rec[6])
            gap_d = min(gap_sec / 86400.0, 365.0)
            dec = math.exp(-gap_d / H2H_HALF_LIFE_DAYS)
            ew = rec[3] * dec
            h2h_dwr, h2h_dss = 1.0 - ((rec[4] * dec + 0.5) / (ew + 1.0)), 1.0 - ((rec[5] * dec + 0.5) / (ew + 1.0))
            is_rematch, rem_won, rem_nsd = (1.0, (-1.0 if rec[7] > 0.5 else 1.0), -rec[8]) if (0 < gap_sec <= REMATCH_WINDOW_SEC) else (0.0, 0.0, 0.0)
        else:
            hm, h2h_wr, h2h_ss, h2h_dwr, h2h_dss, gap_d = 0, 0.5, 0.5, 0.5, 0.5, 365.0
            is_rematch, rem_won, rem_nsd = 0.0, 0.0, 0.0

    h2h_surp = (h2h_dwr - es_prob) * min(hm / 5.0, 1.0)

    vec = np.array([[
        is_bo7, math.log1p(lc), l_pps, l_gap,
        h_es, a_es, es_diff, es_prob, elo_z,
        h_ef, a_ef, ef_diff,
        h_mom, a_mom, h_mom - a_mom,
        h_mv, a_mv, mv_diff, mv_set_prob, mov_z,
        h_le, a_le, le_diff, le_prob, es_diff - le_diff,
        h_rd, a_rd, h_rd + a_rd, h_rd - a_rd,
        math.log1p(h_g), math.log1p(a_g),
        h_ewr, a_ewr, h_ewr - a_ewr,
        h_ess, a_ess, h_ess - a_ess,
        h_w3, a_w3, h_w3 - a_w3,
        h_w10, a_w10, h_w10 - a_w10,
        h_w20, a_w20, h_w20 - a_w20,
        h_w3 - h_w20, a_w3 - a_w20,
        h_nsd10, a_nsd10, h_nsd10 - a_nsd10,
        h_vol10, a_vol10, h_vol10 + a_vol10,
        h_opp10, a_opp10, h_opp10 - a_opp10,
        h_res10, a_res10, h_res10 - a_res10,
        h_sw10, a_sw10, h_sw10 - a_sw10,
        h_dec10, a_dec10,
        h_cl10, a_cl10,
        h_sg, a_sg, h_sg - a_sg,
        h_ssets, a_ssets, h_ssets - a_ssets,
        h_sss, a_sss, h_sss - a_sss,
        h_sechg, a_sechg,
        h_sls, a_sls,
        h_tilt, a_tilt,
        h_mins, a_mins, h_mins - a_mins,
        h_b2b, a_b2b,
        h_7d, a_7d, h_7d - a_7d,
        math.log1p(hm), h2h_wr, h2h_ss,
        h2h_dwr, h2h_dss, gap_d,
        h2h_surp,
        is_rematch, rem_won, rem_nsd,
        h_pps10, a_pps10, 0.5 * (h_pps10 + a_pps10),
    ]], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def run_v16_engine(match: dict) -> dict:
    bundle = _load_bundle()
    st = _CACHE["state"]
    if st is None:
        raise RuntimeError("V16 state not loaded. Load data/v16_state.joblib first.")

    is_bo7 = 1 if int(match.get("best_of") or 5) == 7 else 0
    lg_name = str(match.get("league") or "UNKNOWN").strip()
    lg_id = int(bundle["league_vocab"].get(lg_name, 0))
    n_leagues = int(bundle["n_leagues"])

    X_num = _extract_v16_vec(st, match)
    X_q = bundle["qt"].transform(X_num).astype(np.float32)

    X_tree = pd.DataFrame(X_num, columns=TT_FEATURES_V3)
    X_tree["league_id"] = np.int32(lg_id)
    X_xgb = X_tree.copy()
    X_xgb["league_id"] = pd.Categorical(X_xgb["league_id"], categories=list(range(n_leagues)))

    # Deep ResNet / MLP head (9 outputs: 8 markets + set_share)
    nn_model = _CACHE["nn_model"]
    if nn_model is not None:
        with torch.no_grad():
            nn_9 = torch.sigmoid(
                nn_model(torch.from_numpy(X_q), torch.tensor([lg_id], dtype=torch.int64))
            ).numpy()[0]
    else:
        nn_art = bundle.get("nn_art") or {}
        if nn_art.get("backend") == "sklearn_mlp":
            mdls = nn_art["models"]
            nn_9 = np.array(
                [mdls[n].predict_proba(X_q)[0, 1] for n in bundle["market_names"]]
                + [float(np.clip(mdls["set_share"].predict(X_q)[0], 0.04, 0.96))],
                dtype=np.float32,
            )
        else:
            nn_9 = np.full(9, 0.5, dtype=np.float32)

    # Stage-1 Set-Share Markov
    sp_e = bundle["sp_engine"]
    sp_stack = np.array([[
        float(np.clip(sp_e["lgb"].predict(X_tree)[0], 0.04, 0.96)),
        float(np.clip(sp_e["cat"].predict(X_tree)[0], 0.04, 0.96)),
        float(np.clip(sp_e["xgb"].predict(X_xgb)[0], 0.04, 0.96)),
        float(np.clip(nn_9[8], 0.04, 0.96)),
    ]], dtype=np.float32)
    sp = float(np.clip(sp_e["blender"].predict(sp_stack)[0], 0.04, 0.96))
    mk = _tt_markov_probs_v16(sp, is_bo7)

    m_names = bundle["market_names"]
    markets = []
    for outcome_lbl, (mkt_name, u_key) in MARKET_UKEYS.items():
        if outcome_lbl not in bundle["markets"]:
            continue
        m_idx = m_names.index(outcome_lbl)
        b = bundle["markets"][outcome_lbl]
        st_arr = np.array([[
            b["lgb"].predict_proba(X_tree)[0, 1],
            b["cat"].predict_proba(X_tree)[0, 1],
            b["xgb"].predict_proba(X_xgb)[0, 1],
            float(nn_9[m_idx]),
            b["lr"].predict_proba(X_q)[0, 1],
            mk[outcome_lbl],
        ]], dtype=np.float32)
        prob = float(b["beta_cal"].predict_proba(_beta_features(st_arr))[0, 1])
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