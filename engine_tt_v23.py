"""
V23 Apex Selective-Sniper Inference Engine (347 Features: V22 + 28 V23 + 18 V23.2 Latent).
Bit-exact incremental state matching features_tt_v23.py + verify_v23_v2.py + train_v23_tt.py.
"""
from __future__ import annotations

import math
import os
from collections import deque

import joblib
import numpy as np
import pandas as pd

import engine_tt_v22 as eng22
from features_tt_v22 import TT_FEATURES_V22, league_group, load_tt_dataset, norm_league, norm_name
from features_tt_v23 import _sigmoid
from train_v23_tt import HAS_TORCH, _canonical_raw_preds_v23, mirror_features_v23_full
from verify_v23_v2 import _sig

if HAS_TORCH:
    import torch
    from train_v23_tt import GatedPeriodicDCNNetV23

V23_PATH = os.path.join("models", "v23_tt_master.joblib")
DEFAULT_DB_PATH = "tt_6model_predictions.db"
_CACHE: dict = {}

_V22_P7_IDX = [
    TT_FEATURES_V22.index(c)
    for c in ("elo_slow_prob", "mov_set_prob", "set_elo_prob", "pt_elo_prob", "bt_win_prob", "ts_win_prob", "kalman_win_prob")
]


class UnifiedV23State:
    """Extends UnifiedV22State with the 28 V23 addon states + 18 V23.2 market latent states."""

    def __init__(self, session_gap_sec: int = 14400):
        self.v22 = eng22.UnifiedV22State(session_gap_sec=session_gap_sec)
        self.session_gap_sec = session_gap_sec
        # V23 addon states
        self.elo_ref = {}
        self.last_ts = {}
        self.sess_games, self.sess_wins = {}, {}
        self.last10_opp = {}
        self.melo_r, self.melo_u = {}, {}
        self.pod_opps = {}
        self.set_vol = {}
        # V23.2 latent states
        self.lg_ov_bias = {}
        self.ov_theta = {}
        self.res1_lat, self.swp_lat = {}, {}
        self.res2_lat, self.dom_lat = {}, {}

    def update_batch(self, batch: list[tuple]):
        # 1. Pre-batch V23 & V23.2 expectations (before mutating state)
        pre_list = []
        for h, a, lg_l, ts, bo, hs, as_, tot_pts in batch:
            h_mr, a_mr = self.melo_r.get(h, 0.0), self.melo_r.get(a, 0.0)
            hu = self.melo_u.get(h, (0.0, 0.0, 0.0, 0.0))
            au = self.melo_u.get(a, (0.0, 0.0, 0.0, 0.0))
            style_edge = (hu[0] * au[1] - hu[1] * au[0]) + (hu[2] * au[3] - hu[3] * au[2])
            mr_diff = h_mr - a_mr
            m_prob = _sigmoid(mr_diff + style_edge)
            h_er, a_er = self.elo_ref.get(h, 1500.0), self.elo_ref.get(a, 1500.0)
            es_prob = 1.0 / (1.0 + 10.0 ** (-(h_er - a_er) / 400.0))
            h_sec = max(0, ts - self.last_ts[h]) if h in self.last_ts else 172800
            a_sec = max(0, ts - self.last_ts[a]) if a in self.last_ts else 172800

            lb = self.lg_ov_bias.get(lg_l, 0.95)
            ht, at = self.ov_theta.get(h, 0.0), self.ov_theta.get(a, 0.0)
            p_ov = _sig(lb + ht + at - 0.55 * abs(mr_diff))
            hr1, ar1 = self.res1_lat.get(h, 0.0), self.res1_lat.get(a, 0.0)
            hsw, asw = self.swp_lat.get(h, 0.0), self.swp_lat.get(a, 0.0)
            p_h25 = _sig(1.65 + hr1 - asw + 0.70 * mr_diff)
            p_a25 = _sig(1.65 + ar1 - hsw - 0.70 * mr_diff)
            hr2, ar2 = self.res2_lat.get(h, 0.0), self.res2_lat.get(a, 0.0)
            hdm, adm = self.dom_lat.get(h, 0.0), self.dom_lat.get(a, 0.0)
            p_h15 = _sig(0.65 + hr2 - adm + 1.05 * mr_diff)
            p_a15 = _sig(0.65 + ar2 - hdm - 1.05 * mr_diff)

            pre_list.append((
                h_mr, a_mr, hu, au, m_prob, h_er, a_er, es_prob, h_sec, a_sec,
                lb, ht, at, p_ov, hr1, ar1, hsw, asw, p_h25, p_a25, hr2, ar2, hdm, adm, p_h15, p_a15,
            ))

        # 2. Update underlying V22 state
        self.v22.update_batch(batch)

        # 3. Update V23 & V23.2 states
        for (h, a, lg_l, ts, bo, hs, as_, tot_pts), pre in zip(batch, pre_list):
            tot_sets = hs + as_
            if tot_sets < 3 or hs == as_:
                continue
            (
                h_mr, a_mr, hu, au, m_prob, h_er, a_er, es_prob, h_sec, a_sec,
                lb, ht, at, p_ov, hr1, ar1, hsw, asw, p_h25, p_a25, hr2, ar2, hdm, adm, p_h15, p_a15,
            ) = pre

            h_won = 1.0 if hs > as_ else 0.0
            h_ss, a_ss = hs / tot_sets, as_ / tot_sets
            is_sweep_match = 1.0 if (hs == 0 or as_ == 0) else 0.0

            err = h_ss - m_prob
            self.melo_r[h] = max(-6.0, min(6.0, h_mr + 0.09 * err))
            self.melo_r[a] = max(-6.0, min(6.0, a_mr - 0.09 * err))
            if hu == (0.0, 0.0, 0.0, 0.0):
                hv = (hash(h) % 997) / 997.0 * 0.08 - 0.04
                hu = (hv, -hv, hv * 0.5, hv * 0.5)
            if au == (0.0, 0.0, 0.0, 0.0):
                av = (hash(a) % 997) / 997.0 * 0.08 - 0.04
                au = (av, -av, av * 0.5, av * 0.5)
            self.melo_u[h] = (
                max(-2.5, min(2.5, hu[0] * 0.996 + 0.055 * err * au[1])),
                max(-2.5, min(2.5, hu[1] * 0.996 - 0.055 * err * au[0])),
                max(-2.5, min(2.5, hu[2] * 0.996 + 0.055 * err * au[3])),
                max(-2.5, min(2.5, hu[3] * 0.996 - 0.055 * err * au[2])),
            )
            self.melo_u[a] = (
                max(-2.5, min(2.5, au[0] * 0.996 - 0.055 * err * hu[1])),
                max(-2.5, min(2.5, au[1] * 0.996 + 0.055 * err * hu[0])),
                max(-2.5, min(2.5, au[2] * 0.996 - 0.055 * err * hu[3])),
                max(-2.5, min(2.5, au[3] * 0.996 + 0.055 * err * hu[2])),
            )

            self.elo_ref[h] = h_er + 18.0 * (h_won - es_prob)
            self.elo_ref[a] = a_er - 18.0 * (h_won - es_prob)
            self.set_vol[h] = 0.90 * self.set_vol.get(h, 0.30) + 0.10 * is_sweep_match
            self.set_vol[a] = 0.90 * self.set_vol.get(a, 0.30) + 0.10 * is_sweep_match

            for p, opp, won_p, ss_p, sec_gap, opp_e in (
                (h, a, h_won, h_ss, h_sec, a_er),
                (a, h, 1.0 - h_won, a_ss, a_sec, h_er),
            ):
                if p not in self.last_ts or sec_gap >= self.session_gap_sec:
                    self.sess_games[p], self.sess_wins[p] = 1, (1 if won_p > 0.5 else 0)
                else:
                    self.sess_games[p] += 1
                    self.sess_wins[p] += (1 if won_p > 0.5 else 0)
                self.last_ts[p] = ts
                if p not in self.last10_opp:
                    self.last10_opp[p] = deque(maxlen=10)
                    self.pod_opps[p] = deque(maxlen=12)
                self.last10_opp[p].append(opp_e)
                self.pod_opps[p].append((ts, opp, ss_p))

            # V23.2 latent updates (Bo5 only)
            if bo == 5:
                err_ov = (1.0 if tot_sets >= 4 else 0.0) - p_ov
                self.lg_ov_bias[lg_l] = max(-0.5, min(2.5, lb + 0.015 * err_ov))
                self.ov_theta[h] = max(-2.5, min(2.5, ht * 0.996 + 0.065 * err_ov))
                self.ov_theta[a] = max(-2.5, min(2.5, at * 0.996 + 0.065 * err_ov))

                err_h25, err_a25 = (1.0 if hs >= 1 else 0.0) - p_h25, (1.0 if as_ >= 1 else 0.0) - p_a25
                self.res1_lat[h] = max(-2.5, min(2.5, hr1 * 0.996 + 0.075 * err_h25))
                self.swp_lat[a] = max(-2.5, min(2.5, asw * 0.996 - 0.075 * err_h25))
                self.res1_lat[a] = max(-2.5, min(2.5, ar1 * 0.996 + 0.075 * err_a25))
                self.swp_lat[h] = max(-2.5, min(2.5, hsw * 0.996 - 0.075 * err_a25))

                err_h15, err_a15 = (1.0 if hs >= 2 else 0.0) - p_h15, (1.0 if as_ >= 2 else 0.0) - p_a15
                self.res2_lat[h] = max(-2.5, min(2.5, hr2 * 0.996 + 0.070 * err_h15))
                self.dom_lat[a] = max(-2.5, min(2.5, adm * 0.996 - 0.070 * err_h15))
                self.res2_lat[a] = max(-2.5, min(2.5, ar2 * 0.996 + 0.070 * err_a15))
                self.dom_lat[h] = max(-2.5, min(2.5, hdm * 0.996 - 0.070 * err_a15))

    def extract(self, h: str, a: str, lg_l: str, ts: int, bo: int) -> tuple[list[float], dict]:
        row_301, meta = self.v22.extract(h, a, lg_l, ts, bo)

        h_mr, a_mr = self.melo_r.get(h, 0.0), self.melo_r.get(a, 0.0)
        hu = self.melo_u.get(h, (0.0, 0.0, 0.0, 0.0))
        au = self.melo_u.get(a, (0.0, 0.0, 0.0, 0.0))
        style_edge = (hu[0] * au[1] - hu[1] * au[0]) + (hu[2] * au[3] - hu[3] * au[2])
        mr_diff = h_mr - a_mr
        m_logit = mr_diff + style_edge
        m_prob = _sigmoid(m_logit)
        h_unorm = math.sqrt(sum(v * v for v in hu))
        a_unorm = math.sqrt(sum(v * v for v in au))

        h_er, a_er = self.elo_ref.get(h, 1500.0), self.elo_ref.get(a, 1500.0)
        es_prob = 1.0 / (1.0 + 10.0 ** (-(h_er - a_er) / 400.0))
        h_sec = max(0, ts - self.last_ts[h]) if (h in self.last_ts and ts > 0) else 172800
        a_sec = max(0, ts - self.last_ts[a]) if (a in self.last_ts and ts > 0) else 172800

        hp_q, ap_q = self.pod_opps.get(h), self.pod_opps.get(a)
        if hp_q and ap_q and ts > 0:
            h_map = {opp: ss for t0, opp, ss in hp_q if 0 <= (ts - t0) <= self.session_gap_sec}
            a_map = {opp: ss for t0, opp, ss in ap_q if 0 <= (ts - t0) <= self.session_gap_sec}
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

        h_avg_opp = (sum(self.last10_opp[h]) / len(self.last10_opp[h])) if (h in self.last10_opp and self.last10_opp[h]) else 1500.0
        a_avg_opp = (sum(self.last10_opp[a]) / len(self.last10_opp[a])) if (a in self.last10_opp and self.last10_opp[a]) else 1500.0
        h_step, a_step = (a_er - h_avg_opp) / 400.0, (h_er - a_avg_opp) / 400.0
        h_dr = 1.0 if (h in self.last_ts and h_sec < self.session_gap_sec and self.sess_games[h] >= 2 and self.sess_wins[h] == 0) else 0.0
        a_dr = 1.0 if (a in self.last_ts and a_sec < self.session_gap_sec and self.sess_games[a] >= 2 and self.sess_wins[a] == 0) else 0.0
        h_sv, a_sv = self.set_vol.get(h, 0.30), self.set_vol.get(a, 0.30)

        p8 = [row_301[idx] for idx in _V22_P7_IDX] + [m_prob]
        p_mean = sum(p8) / 8.0
        p_std = math.sqrt(sum((x - p_mean) ** 2 for x in p8) / 8.0)
        p_rng = max(p8) - min(p8)

        addon_28 = [
            abs(style_edge), abs(mr_diff), math.log1p(p_cnt), p_std, p_rng, max(h_step, a_step), h_dr + a_dr, h_sv + a_sv,
            h_mr, a_mr, h_unorm, a_unorm, h_pco, a_pco, h_step, a_step, h_dr, a_dr, h_sv, a_sv,
            mr_diff, style_edge, m_logit, p_edge, h_step - a_step, m_prob - es_prob,
            m_prob, p_mean,
        ]

        # V23.2 18 latent features
        lb = self.lg_ov_bias.get(lg_l, 0.95)
        ht, at = self.ov_theta.get(h, 0.0), self.ov_theta.get(a, 0.0)
        p_ov = _sig(lb + ht + at - 0.55 * abs(mr_diff))
        hr1, ar1 = self.res1_lat.get(h, 0.0), self.res1_lat.get(a, 0.0)
        hsw, asw = self.swp_lat.get(h, 0.0), self.swp_lat.get(a, 0.0)
        p_h25, p_a25 = _sig(1.65 + hr1 - asw + 0.70 * mr_diff), _sig(1.65 + ar1 - hsw - 0.70 * mr_diff)
        hr2, ar2 = self.res2_lat.get(h, 0.0), self.res2_lat.get(a, 0.0)
        hdm, adm = self.dom_lat.get(h, 0.0), self.dom_lat.get(a, 0.0)
        p_h15, p_a15 = _sig(0.65 + hr2 - adm + 1.05 * mr_diff), _sig(0.65 + ar2 - hdm - 1.05 * mr_diff)

        pm = max(0.05, min(0.95, p_mean))
        rho = max(0.0, min(0.35, 0.35 * ((h_sv + a_sv) - 0.45)))
        p3_sw = (pm ** 3) + rho * pm * (1.0 - pm) * (1.0 + pm)
        q3_sw = ((1.0 - pm) ** 3) + rho * pm * (1.0 - pm) * (2.0 - pm)
        p_ov_bb = max(0.02, min(0.98, 1.0 - p3_sw - q3_sw))

        addon_18 = [
            p_ov, ht + at, ht, at, ht - at,
            p_h25, p_a25, hr1, ar1, hsw, asw,
            p_h15, p_a15, hr2, ar2, hdm, adm,
            p_ov_bb,
        ]
        meta_out = dict(meta)
        meta_out["engine"] = "V23"
        return row_301 + addon_28 + addon_18, meta_out


def _feed_dataframe_to_state(st: UnifiedV23State, df: pd.DataFrame):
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
    if "v23" not in _CACHE:
        if not os.path.exists(V23_PATH):
            raise FileNotFoundError(f"Missing {V23_PATH}.")
        v23 = joblib.load(V23_PATH)
        lg_vocab_l = {norm_league(k).lower(): v for k, v in v23["lg_vocab"].items()}
        grp_vocab_l = {norm_league(k).lower(): v for k, v in v23["grp_vocab"].items()}
        known_lg = list(set(lg_vocab_l.keys()) | eng22.SHARP_LEAGUES | eng22.BLACKLIST_LEAGUES)

        nn_model, device = None, None
        if HAS_TORCH and v23.get("nn_art") is not None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            na = v23["nn_art"]
            nn_model = GatedPeriodicDCNNetV23(na["n_num"], na["n_lg"], na["n_grp"], hidden=384).to(device)
            nn_model.load_state_dict({k: v.to(device) for k, v in na["state_dict"].items()})
            nn_model.eval()

        _CACHE.update({
            "v23": v23, "lg_vocab_l": lg_vocab_l, "grp_vocab_l": grp_vocab_l,
            "known_lg": known_lg, "nn_model": nn_model, "device": device,
        })

    if load_state and "state" not in _CACHE:
        df = load_tt_dataset()
        st = UnifiedV23State()
        _feed_dataframe_to_state(st, df)
        _CACHE["state"] = st
        _CACHE["max_csv_ts"] = int(df["Timestamp"].max()) if len(df) else 0
    return _CACHE


def run_v23_engine(match_data: dict) -> dict:
    bundle = _load_bundle(load_state=True)
    st = bundle["state"]
    lg_l = eng22.normalize_league_v22(match_data.get("league", "UNKNOWN"), bundle["known_lg"])
    grp_l = league_group(lg_l)
    bo = eng22._resolve_best_of(match_data)
    h, a = norm_name(match_data["home_team"]), norm_name(match_data["away_team"])
    ts = int(match_data.get("start_ts") or 0)

    row_347, meta = st.extract(h, a, lg_l, ts, bo)
    X_347 = np.nan_to_num(np.asarray([row_347], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lg_id = np.asarray([bundle["lg_vocab_l"].get(lg_l, 0)], dtype=np.int64)
    grp_id = np.asarray([bundle["grp_vocab_l"].get(grp_l, 0)], dtype=np.int64)

    p_dir, _, _ = _canonical_raw_preds_v23(bundle["v23"], X_347, lg_id, grp_id, bundle["nn_model"], bundle["device"])
    p_swp, _, _ = _canonical_raw_preds_v23(bundle["v23"], mirror_features_v23_full(X_347), lg_id, grp_id, bundle["nn_model"], bundle["device"])

    h_ml = 0.5 * (p_dir["ML"] + (1.0 - p_swp["ML"]))
    a_ml = 1.0 - h_ml
    h_p15 = np.maximum(p_dir["+1.5 Sets"], h_ml)
    a_p15 = np.maximum(p_swp["+1.5 Sets"], a_ml)
    h_p25 = np.maximum(p_dir["+2.5 Sets"], h_p15)
    a_p25 = np.maximum(p_swp["+2.5 Sets"], a_p15)
    ov35 = 0.5 * (p_dir["Over 3.5 Sets"] + p_swp["Over 3.5 Sets"])

    probs = {
        "Home ML": h_ml, "Away ML": a_ml,
        "Home -1.5 Sets": 1.0 - a_p15, "Away -1.5 Sets": 1.0 - h_p15,
        "Home +1.5 Sets": h_p15, "Away +1.5 Sets": a_p15,
        "Home +2.5 Sets": h_p25, "Away +2.5 Sets": a_p25,
        "Over 3.5 Sets": ov35, "Under 3.5 Sets": 1.0 - ov35,
    }
    markets = []
    for t_name, m_cat, out_lbl, u_key in eng22.V22_TARGETS_MAP:
        pv = float(probs[t_name][0])
        markets.append({
            "market": m_cat, "outcome": out_lbl, "u_key": u_key,
            "prob_pct": round(pv * 100.0, 2),
            "fair_odds": round(1.0 / max(min(pv, 0.992), 0.01), 3),
        })
    return {"markets": markets, "meta": meta}