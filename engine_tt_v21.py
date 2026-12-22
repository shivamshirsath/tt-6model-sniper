"""
V21 Tail-Safe Sniper Inference Engine (261 Features | TTA).
Reuses UnifiedV22State (data/v22_state.joblib) by slicing exact TT_FEATURES_V21 columns.
"""
from __future__ import annotations

import os
import joblib
import numpy as np

import engine_tt_v22 as eng22
from features_tt_v21 import TT_FEATURES_V21, mirror_features_v21
from features_tt_v22 import TT_FEATURES_V22, league_group, norm_league, norm_name
from train_v21_tt import HAS_TORCH, _canonical_raw_preds_v21

if HAS_TORCH:
    import torch
    from train_v21_tt import PeriodicDCNResNetV21

V21_PATH = os.path.join("models", "v21_tt_master.joblib")
DEFAULT_DB_PATH = "tt_6model_predictions.db"
_CACHE: dict = {}

_V21_FROM_V22_IDX = np.array([TT_FEATURES_V22.index(c) for c in TT_FEATURES_V21], dtype=np.int64)


def _load_bundle() -> dict:
    if "v21" not in _CACHE:
        if not os.path.exists(V21_PATH):
            raise FileNotFoundError(f"Missing {V21_PATH}.")
        v21 = joblib.load(V21_PATH)
        lg_vocab_l = {norm_league(k).lower(): v for k, v in v21["lg_vocab"].items()}
        grp_vocab_l = {norm_league(k).lower(): v for k, v in v21["grp_vocab"].items()}
        known_lg = list(set(lg_vocab_l.keys()) | eng22.SHARP_LEAGUES | eng22.BLACKLIST_LEAGUES)

        nn_model, device = None, None
        if HAS_TORCH and v21.get("nn_art") is not None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            na = v21["nn_art"]
            nn_model = PeriodicDCNResNetV21(na["n_num"], na["n_lg"], na["n_grp"], hidden=384).to(device)
            nn_model.load_state_dict({k: v.to(device) for k, v in na["state_dict"].items()})
            nn_model.eval()

        _CACHE.update({
            "v21": v21, "lg_vocab_l": lg_vocab_l, "grp_vocab_l": grp_vocab_l,
            "known_lg": known_lg, "nn_model": nn_model, "device": device,
        })
    return _CACHE


def run_v21_engine(match_data: dict) -> dict:
    bundle = _load_bundle()
    st22 = _CACHE.get("state") or eng22._CACHE["state"]
    lg_l = eng22.normalize_league_v22(match_data.get("league", "UNKNOWN"), bundle["known_lg"])
    grp_l = league_group(lg_l)
    bo = eng22._resolve_best_of(match_data)
    h, a = norm_name(match_data["home_team"]), norm_name(match_data["away_team"])
    ts = int(match_data.get("start_ts") or 0)

    row_301, meta = st22.extract(h, a, lg_l, ts, bo)
    X_261 = np.asarray([row_301], dtype=np.float32)[:, _V21_FROM_V22_IDX]
    X_261 = np.nan_to_num(X_261, nan=0.0, posinf=0.0, neginf=0.0)
    lg_id = np.asarray([bundle["lg_vocab_l"].get(lg_l, 0)], dtype=np.int64)
    grp_id = np.asarray([bundle["grp_vocab_l"].get(grp_l, 0)], dtype=np.int64)

    p_dir, s_dir = _canonical_raw_preds_v21(bundle["v21"], X_261, lg_id, grp_id, bundle["nn_model"], bundle["device"])
    p_swp, s_swp = _canonical_raw_preds_v21(bundle["v21"], mirror_features_v21(X_261), lg_id, grp_id, bundle["nn_model"], bundle["device"])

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
    meta_out = dict(meta)
    meta_out["engine"] = "V21"
    return {"markets": markets, "meta": meta_out}