"""
Lightweight V12 Orthogonal Inference Engine (MLP + RBF Kernel + ExtraTrees)
Reuses data/v10_state.joblib (same 35 TT_FEATURES as V10).
"""
from __future__ import annotations

import os
import joblib
import numpy as np

import engine_tt_v10 as eng10

MODEL_PATH = os.path.join("models", "v12_tt_sniper.joblib")
DEFAULT_DB_PATH = "tt_l3_high_odds.db"

_CACHE = {
    "bundle": None,
    "state": None,
    "max_csv_ts": 0,
}

MARKET_UKEYS = {
    "Home ML": ("Moneyline", "Moneyline | Home ML"),
    "Away ML": ("Moneyline", "Moneyline | Away ML"),
    "Home +1.5 Sets": ("Set Handicap", "Set Handicap | Home +1.5 Sets"),
    "Away +1.5 Sets": ("Set Handicap", "Set Handicap | Away +1.5 Sets"),
    "Home +2.5 Sets": ("Set Handicap", "Set Handicap | Home +2.5 Sets"),
    "Away +2.5 Sets": ("Set Handicap", "Set Handicap | Away +2.5 Sets"),
}


def _load_bundle():
    if _CACHE["bundle"] is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Missing {MODEL_PATH}. Copy v12_tt_sniper.joblib into models/.")
        _CACHE["bundle"] = joblib.load(MODEL_PATH)
    return _CACHE["bundle"]


def _feed_dataframe_to_state(state, df):
    if hasattr(eng10, "_feed_dataframe_to_state"):
        return eng10._feed_dataframe_to_state(state, df)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _get_field(st, key: str, default=None):
    if isinstance(st, dict):
        return st.get(key, default)
    return getattr(st, key, default)


def _extract_v10_feature_vec(st, match: dict) -> np.ndarray:
    """Builds the exact 35 TT_FEATURES vector from v10_state for a single match."""
    # Use engine_tt_v10's own feature builder if available
    for fn_name in ("_build_feature_row", "build_match_features", "_extract_features"):
        fn = getattr(eng10, fn_name, None)
        if callable(fn):
            try:
                vec = fn(st, match)
                arr = np.asarray(vec, dtype=np.float32).reshape(1, -1)
                if arr.shape[1] == 35:
                    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            except Exception:
                pass

    # Fallback: read directly from v10_state dicts/attributes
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

    hw_q = last10_w.get(h) or []
    aw_q = last10_w.get(a) or []
    hsd_q = last10_sd.get(h) or []
    asd_q = last10_sd.get(a) or []
    hp_q = last10_pts.get(h) or []
    ap_q = last10_pts.get(a) or []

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


def run_v12_engine(match: dict) -> dict:
    """Runs V12 Orthogonal Trio (MLP + RBF + ExtraTrees) and returns standard engine output."""
    bundle = _load_bundle()
    st = _CACHE["state"]
    if st is None:
        raise RuntimeError("V12 state not loaded. Load v10_state.joblib into _CACHE['state'] first.")

    is_bo7 = 1 if int(match.get("best_of") or 5) == 7 else 0
    X_raw = _extract_v10_feature_vec(st, match)
    X_q = bundle["qt"].transform(X_raw)
    X_r = bundle["rs"].transform(X_raw)

    markets = []
    for outcome_lbl, (mkt_name, u_key) in MARKET_UKEYS.items():
        clf_b = bundle["classifiers"].get(outcome_lbl)
        if not clf_b:
            continue
        s12 = np.column_stack([
            clf_b["mlp"].predict_proba(X_q)[:, 1],
            clf_b["rbf"].predict_proba(X_q)[:, 1],
            clf_b["et"].predict_proba(X_r)[:, 1],
        ])
        prob = float(clf_b["cal"].predict_proba(_logit(s12))[0, 1])
        prob_pct = round(prob * 100.0, 2)
        fair_odds = round(1.0 / max(prob, 0.01), 2)
        markets.append({
            "u_key": u_key,
            "market": mkt_name,
            "outcome": outcome_lbl,
            "prob_pct": prob_pct,
            "fair_odds": fair_odds,
        })

    return {
        "meta": {"is_bo7": is_bo7, "is_blacklisted": False},
        "markets": markets,
    }