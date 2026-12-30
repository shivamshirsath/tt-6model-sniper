"""
Unified 3-Engine Balanced Cloud Runner (V18–V23 | Zero-Leakage | Shared ₹5,800 Bankroll)
- Engine 1 (SAFE  | 1.15–1.30x): V18+V22 (Prob>=85%, EV 2.5–10%, Std<=0.017, Gap<=1.0%) -> 7.0% Comp
- Engine 2 (MID   | 1.31–1.45x): V19+V20+V21+V22 (Prob>=65%, EV 3–15%, Std<=0.020, Gap<=2.0%) -> 4.0% Comp
- Engine 3 (VALUE | 2.00–2.45x): HBC 6M Tier C (2+ Presets, Avg EV 5–22%, Std<=1.5%) -> 3.5% Comp
Priority on match overlap: VALUE > SAFE > MID | Rounded to nearest ₹5 (min ₹50) | No Daily Stop-Loss
"""
from __future__ import annotations

import html
import json
import os
import re
import sqlite3
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd

import db_tt as db_mod
import engine_tt_v18 as eng18
import engine_tt_v19 as eng19
import engine_tt_v20 as eng20
import engine_tt_v21 as eng21
import engine_tt_v22 as eng22
import engine_tt_v23 as eng23
from features_tt_v22 import norm_league
from odds_scraper_tt import (
    create_1xlite_booking_code,
    scrape_1xlite_tt_odds,
    scrape_1xlite_tt_odds_with_meta,
)
from scraper_tt import (
    DEFAULT_BASE_URL,
    IST,
    extract_player_last5_from_results,
    fetch_1xlite_live_and_line_tt,
    fetch_1xlite_results_for_utc_day,
    filter_immediate_next_window,
    norm_player,
)

# =====================================================================
# DEDICATED UNIFIED DATABASE FOR 3-ENGINE BALANCED PORTFOLIO
# =====================================================================
DB_PATH = "tt_3engine_balanced.db"
for _attr in ("DB_FILE", "DB_PATH", "DB_NAME", "DEFAULT_DB_PATH"):
    if hasattr(db_mod, _attr):
        setattr(db_mod, _attr, DB_PATH)

ENGINES = {
    "V18": (eng18, os.path.join("data", "v18_state.joblib"), "run_v18_engine"),
    "V19": (eng19, os.path.join("data", "v19_state.joblib"), "run_v19_engine"),
    "V20": (eng20, os.path.join("data", "v20_state.joblib"), "run_v20_engine"),
    "V21": (eng21, None, "run_v21_engine"),
    "V22": (eng22, os.path.join("data", "v22_state.joblib"), "run_v22_engine"),
    "V23": (eng23, os.path.join("data", "v23_state.joblib"), "run_v23_engine"),
}
ELITE5 = ("V19", "V20", "V21", "V22", "V23")
INDEP3 = ("V18", "V22", "V23")

for _m_eng, _, _ in ENGINES.values():
    if hasattr(_m_eng, "DEFAULT_DB_PATH"):
        _m_eng.DEFAULT_DB_PATH = DB_PATH

RECENT_RESULTS_CSV = os.path.join("data", "cloud_recent_results.csv")
OPENING_ODDS_PATH = os.path.join("data", "opening_odds_3engine.json")
SUMMARY_MD_PATH = "LATEST_PICKS.md"
DASHBOARD_JSON_PATH = os.path.join("docs", "dashboard_data.json")

# Playable Markets
ALL8_OUTCOMES = {
    "Home ML", "Away ML",
    "Home -1.5 Sets", "Away -1.5 Sets",
    "Home +1.5 Sets", "Away +1.5 Sets",
    "Home +2.5 Sets", "Away +2.5 Sets",
}
VALUE_OUTCOMES = {"Home ML", "Away ML", "Home +1.5 Sets", "Away +1.5 Sets"}

BANNED_LEAGUES_EXTRA = {
    "masters. belarus", "masters. russia", "masters. russia. women",
    "masters. poland", "masters. spain", "masters. china",
    "setka cup. women", "setka cup. moldova", "setka cup. paris", "setka cup. prague",
    "tt-cup. poland", "tt-cup. czech republic", "pro league. czech republic",
}

# Balanced Compounding Stake % (Shared Bankroll)
STAKE_PCT = {
    "SAFE": 0.070,   # 7.0% -> ₹405 on ₹5,800
    "MID": 0.040,    # 4.0% -> ₹230 on ₹5,800
    "VALUE": 0.035,  # 3.5% -> ₹205 on ₹5,800
}
ENGINE_PRIO = {"VALUE": 0, "SAFE": 1, "MID": 2}
SESSION_GAP_MINS = 360.0
MIN_REST_MINS = 45.0


def _env_float(name: str, default: float) -> float:
    raw = str(os.getenv(name, "")).strip()
    try:
        return float(raw) if raw else default
    except Exception:
        return default


def _env_int(name: str, default: int) -> int:
    raw = str(os.getenv(name, "")).strip()
    try:
        return int(float(raw)) if raw else default
    except Exception:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = str(os.getenv(name, "")).strip().lower()
    if raw in ("1", "true", "yes", "y", "on"):
        return True
    if raw in ("0", "false", "no", "n", "off"):
        return False
    return default


def _league_family(league_name: str) -> str:
    s = str(league_name or "").strip().lower()
    if "pro league" in s or "liga pro" in s:
        return "ProLeague"
    if "setka" in s:
        return "SetkaCup"
    if "tt-cup" in s or "tt cup" in s:
        return "TT-Cup"
    if "elite" in s:
        return "EliteSeries"
    return "Other"


def _is_banned_league(league_name: str) -> bool:
    raw_low = re.sub(r"\s+", " ", str(league_name or "").strip().lower())
    for p in ("table tennis.", "table tennis -", "table tennis:"):
        if raw_low.startswith(p):
            raw_low = raw_low[len(p):].strip()
    if raw_low in BANNED_LEAGUES_EXTRA or "masters" in raw_low:
        return True
    if _league_family(raw_low) == "Other":
        return True
    for eng, _, _ in ENGINES.values():
        bl = getattr(eng, "BLACKLIST_LEAGUES", set()) or set()
        if league_name in bl or raw_low in {str(x).strip().lower() for x in bl}:
            return True
    return False


def send_telegram(text_html: str) -> bool:
    token = str(os.getenv("TG_BOT_TOKEN", "")).strip()
    chat_id = str(os.getenv("TG_CHAT_ID", "")).strip()
    if not token or not chat_id:
        print("[Telegram] Skipped (TG_BOT_TOKEN or TG_CHAT_ID not set).")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = [text_html[i:i + 3900] for i in range(0, len(text_html), 3900)] or [""]
    ok_all = True
    for ch in chunks:
        data = urllib.parse.urlencode({
            "chat_id": chat_id,
            "text": ch,
            "parse_mode": "HTML",
            "disable_web_page_preview": "true",
        }).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=data, method="POST")
            with urllib.request.urlopen(req, timeout=20) as resp:
                if resp.status != 200:
                    ok_all = False
        except Exception as e:
            print(f"[Telegram] Send failed: {e}")
            ok_all = False
    return ok_all


# =====================================================================
# 0. OPENING ODDS, ANTI-DRIFT & CLV TRACKER
# =====================================================================
def _load_opening_odds() -> dict:
    if os.path.exists(OPENING_ODDS_PATH):
        try:
            with open(OPENING_ODDS_PATH, "r", encoding="utf-8") as f:
                d = json.load(f)
                if isinstance(d, dict):
                    return d
        except Exception:
            pass
    return {}


def _save_opening_odds(store: dict):
    now_ts = int(datetime.now(timezone.utc).timestamp())
    cutoff = now_ts - (72 * 3600)
    clean = {k: v for k, v in store.items() if isinstance(v, dict) and int(v.get("ts", 0)) >= cutoff}
    os.makedirs("data", exist_ok=True)
    with open(OPENING_ODDS_PATH, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2)


def _record_opening_odds(store: dict, match_id: int, odds: dict):
    if not odds:
        return
    now_ts = int(datetime.now(timezone.utc).timestamp())
    for u_key, val in odds.items():
        try:
            fval = float(val or 0.0)
        except Exception:
            continue
        if fval <= 1.01:
            continue
        k = f"{int(match_id)}|{u_key}"
        if k not in store:
            store[k] = {"odd": round(fval, 3), "ts": now_ts}


def _get_odds_drift(store: dict, match_id: int, u_key: str, current_odd: float) -> float:
    rec = store.get(f"{int(match_id)}|{u_key}")
    if not rec:
        return 0.0
    try:
        open_odd = float(rec.get("odd", 0.0))
        return round(float(current_odd) - open_odd, 3) if open_odd > 1.01 else 0.0
    except Exception:
        return 0.0


def _init_clv_table():
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS clv_tracker (
                match_id INTEGER,
                u_key TEXT,
                outcome TEXT,
                alert_odd REAL,
                closing_odd REAL,
                clv_pct REAL,
                updated_at TEXT,
                PRIMARY KEY (match_id, u_key)
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def _log_clv_alert(match_id: int, u_key: str, outcome: str, alert_odd: float):
    now_iso = datetime.now(IST).isoformat(timespec="seconds")
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            """
            INSERT OR IGNORE INTO clv_tracker (match_id, u_key, outcome, alert_odd, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (int(match_id), str(u_key), str(outcome), float(alert_odd), now_iso),
        )
        conn.commit()
    finally:
        conn.close()


def _update_clv_closing(match_id: int, odds: dict):
    if not odds:
        return
    now_iso = datetime.now(IST).isoformat(timespec="seconds")
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute(
            "SELECT u_key, alert_odd FROM clv_tracker WHERE match_id = ?", (int(match_id),)
        ).fetchall()
        for u_key, alert_odd in rows:
            c_odd = float(odds.get(u_key) or 0.0)
            if c_odd > 1.01 and float(alert_odd or 0.0) > 1.01:
                clv_pct = round(((float(alert_odd) / c_odd) - 1.0) * 100.0, 2)
                conn.execute(
                    "UPDATE clv_tracker SET closing_odd=?, clv_pct=?, updated_at=? WHERE match_id=? AND u_key=?",
                    (c_odd, clv_pct, now_iso, int(match_id), u_key),
                )
        conn.commit()
    finally:
        conn.close()


# =====================================================================
# 1. 6-MODEL STATE LOADER + SESSION/CHAOS TRACKER
# =====================================================================
class IntradayStateTracker:
    def __init__(self, history_df: pd.DataFrame):
        self.recent_matches = defaultdict(list)
        self.last_score: dict[str, tuple[int, int]] = {}
        self.last_ts: dict[str, int] = {}
        self.player_brier = defaultdict(lambda: deque(maxlen=8))

        if history_df is not None and not history_df.empty:
            df_s = history_df.sort_values(["Timestamp", "MatchID"], kind="mergesort")
            for r in df_s.itertuples(index=False):
                ts = int(getattr(r, "Timestamp", 0) or 0)
                if ts <= 0:
                    continue
                hs, as_ = int(getattr(r, "HomeSets", 0) or 0), int(getattr(r, "AwaySets", 0) or 0)
                if hs == as_:
                    continue
                h = norm_player(str(getattr(r, "HomeTeam", "") or ""))
                a = norm_player(str(getattr(r, "AwayTeam", "") or ""))
                if not h or not a:
                    continue
                if hs > as_:
                    self.recent_matches[h].append((ts, "W"))
                    self.recent_matches[a].append((ts, "L"))
                else:
                    self.recent_matches[a].append((ts, "W"))
                    self.recent_matches[h].append((ts, "L"))
                self.last_score[h] = (hs, as_)
                self.last_score[a] = (as_, hs)
                self.last_ts[h] = ts
                self.last_ts[a] = ts

        try:
            finished = []
            for row in db_mod.get_all_matches():
                m = db_mod.get_match_by_id(row[0])
                if not m or m.get("status") != "Finished":
                    continue
                sc = str(m.get("actual_score") or "")
                if ":" not in sc:
                    continue
                hs, as_ = [int(x) for x in sc.split(":", 1)]
                if hs == as_:
                    continue
                bookie = m.get("bookie_odds") or {}
                h_o = float(bookie.get("Moneyline | Home ML") or bookie.get("Home ML") or 0.0)
                a_o = float(bookie.get("Moneyline | Away ML") or bookie.get("Away ML") or 0.0)
                if h_o > 1.01 and a_o > 1.01:
                    finished.append((int(m.get("start_ts") or 0), norm_player(m["home_team"]), norm_player(m["away_team"]), hs, as_, h_o, a_o))
            finished.sort(key=lambda x: x[0])
            for _, h, a, hs, as_, h_o, a_o in finished:
                fair_h = (1.0 / h_o) / ((1.0 / h_o) + (1.0 / a_o))
                err = (fair_h - (1.0 if hs > as_ else 0.0)) ** 2
                self.player_brier[h].append(err)
                self.player_brier[a].append(err)
        except Exception:
            pass

    def get_session_hist(self, player: str, target_ts: int, gap_mins: float = SESSION_GAP_MINS) -> str:
        matches = self.recent_matches.get(player)
        if not matches:
            return ""
        gap_secs = gap_mins * 60.0
        ref_ts = target_ts
        sess = []
        for ts, res in reversed(matches):
            if ts >= target_ts:
                continue
            if (ref_ts - ts) > gap_secs:
                break
            sess.append(res)
            ref_ts = ts
        sess.reverse()
        return "".join(sess)

    def get_avg_chaos(self, h_norm: str, a_norm: str) -> float:
        hc = float(np.mean(self.player_brier[h_norm])) if len(self.player_brier[h_norm]) >= 3 else 0.25
        ac = float(np.mean(self.player_brier[a_norm])) if len(self.player_brier[a_norm]) >= 3 else 0.25
        return 0.5 * (hc + ac)


def load_and_sync_all_states(base_url: str) -> tuple[list[dict], IntradayStateTracker]:
    state_cache = {}
    min_base_ts = 10**18
    for tag, (eng, st_path, _) in ENGINES.items():
        if not st_path:
            continue
        if st_path not in state_cache:
            if not os.path.exists(st_path):
                raise FileNotFoundError(f"Missing {st_path} for {tag}.")
            snap = joblib.load(st_path)
            state_cache[st_path] = (snap["state"], int(snap.get("max_ts") or 0))
        mts = state_cache[st_path][1]
        if mts < min_base_ts:
            min_base_ts = mts

    now_utc = datetime.now(timezone.utc)
    utc_days = [(now_utc - timedelta(days=d)).strftime("%Y-%m-%d") for d in (2, 1, 0)]
    fresh_rows = []
    for ud in utc_days:
        try:
            fresh_rows.extend(fetch_1xlite_results_for_utc_day(ud, base_url=base_url))
        except Exception as e:
            print(f"[Results] Failed UTC {ud}: {e}")

    cols = ["MatchID", "Timestamp", "League", "BestOf", "HomeTeam", "AwayTeam", "HomeSets", "AwaySets", "TotalPts"]
    existing_df = pd.read_csv(RECENT_RESULTS_CSV) if os.path.exists(RECENT_RESULTS_CSV) else pd.DataFrame(columns=cols)

    fresh_clean = []
    for r in fresh_rows:
        try:
            ts = int(r.get("Timestamp") or 0)
            hs, as_ = int(r.get("HomeSets") or 0), int(r.get("AwaySets") or 0)
            if ts <= 0 or hs == as_ or max(hs, as_) not in (3, 4):
                continue
            bo = int(r.get("BestOf") or (7 if max(hs, as_) == 4 else 5))
            fresh_clean.append({
                "MatchID": int(pd.to_numeric(r.get("MatchID"), errors="coerce") or 0),
                "Timestamp": ts,
                "League": norm_league(r.get("League")),
                "BestOf": bo,
                "HomeTeam": str(r.get("HomeTeam") or "").strip(),
                "AwayTeam": str(r.get("AwayTeam") or "").strip(),
                "HomeSets": hs,
                "AwaySets": as_,
                "TotalPts": float(r.get("TotalPts") or 0.0),
            })
        except Exception:
            continue

    merged = pd.concat([existing_df, pd.DataFrame(fresh_clean, columns=cols)], ignore_index=True)
    if not merged.empty:
        merged["Timestamp"] = pd.to_numeric(merged["Timestamp"], errors="coerce").fillna(0).astype("int64")
        merged["MatchID"] = pd.to_numeric(merged["MatchID"], errors="coerce").fillna(0).astype("int64")
        has_id = merged["MatchID"] > 0
        a = merged[has_id].drop_duplicates(subset=["MatchID"], keep="last")
        b = merged[~has_id].drop_duplicates(subset=["Timestamp", "HomeTeam", "AwayTeam", "HomeSets", "AwaySets"], keep="last")
        merged = pd.concat([a, b], ignore_index=True).sort_values(["Timestamp", "MatchID"], kind="mergesort").reset_index(drop=True)
        keep_cut = int((now_utc - timedelta(days=14)).timestamp())
        merged = merged[merged["Timestamp"] >= min(min_base_ts, keep_cut)].copy()
        os.makedirs("data", exist_ok=True)
        merged.to_csv(RECENT_RESULTS_CSV, index=False)

    tracker = IntradayStateTracker(merged)

    max_csv_ts = int(merged["Timestamp"].max()) if not merged.empty else 0
    replayed_log = []
    for tag, (eng, st_path, _) in ENGINES.items():
        if not st_path:
            continue
        st, mts = state_cache[st_path]
        sub = merged[merged["Timestamp"] > mts] if not merged.empty else pd.DataFrame()
        if not sub.empty and hasattr(eng, "_feed_dataframe_to_state"):
            eng._feed_dataframe_to_state(st, sub)
        eng._CACHE["state"] = st
        eng._CACHE["max_csv_ts"] = max(max_csv_ts, mts)
        replayed_log.append(f"{tag}:{len(sub)}")

    print(f"[State] Loaded 6-Model states | Replayed -> {', '.join(replayed_log)} | Tracker rows: {len(merged)}")
    return fresh_rows, tracker


# =====================================================================
# 2. AUTO-GRADER (ALL 8 PLAYABLE MARKETS)
# =====================================================================
def _norm_series(league_str: str) -> str:
    s = re.sub(r"\s+", " ", str(league_str or "").strip().lower())
    for pref in ("table tennis.", "table tennis -", "table tennis:"):
        if s.startswith(pref):
            s = s[len(pref):].strip()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()


def _series_match_score(lg_a: str, lg_b: str) -> int:
    na, nb = _norm_series(lg_a), _norm_series(lg_b)
    if not na or not nb or na == "unknown" or nb == "unknown":
        return 1
    if na == nb:
        return 3
    if na in nb or nb in na:
        return 2
    stop = {"table", "tennis", "cup", "league", "series", "tour", "open", "men", "women"}
    ta, tb = set(na.split()) - stop, set(nb.split()) - stop
    if ta and tb and (ta & tb):
        return 1
    return 1 if (set(na.split()) & set(nb.split())) else 0


def _parse_ist_date_time_to_ts(date_str: str, ist_time_str: str) -> int:
    if not date_str or not ist_time_str:
        return 0
    m_time = re.search(r"(\d{1,2}):(\d{2})", str(ist_time_str))
    if not m_time:
        return 0
    try:
        dt_ist = datetime.strptime(str(date_str).strip()[:10], "%Y-%m-%d").replace(
            hour=int(m_time.group(1)), minute=int(m_time.group(2)), tzinfo=IST
        )
        return int(dt_ist.timestamp())
    except Exception:
        return 0


def _resolve_leg_start_ts(lg: dict, sl: dict, db_by_mid: dict, db_by_gid: dict) -> int:
    try:
        if int(lg.get("Start TS") or 0) > 0:
            return int(lg["Start TS"])
    except Exception:
        pass
    mid = lg.get("Match ID")
    if mid in db_by_mid and int(db_by_mid[mid].get("start_ts") or 0) > 0:
        return int(db_by_mid[mid]["start_ts"])
    gid = str(lg.get("Game ID") or "").strip()
    if gid and gid in db_by_gid and int(db_by_gid[gid].get("start_ts") or 0) > 0:
        return int(db_by_gid[gid]["start_ts"])
    return _parse_ist_date_time_to_ts(lg.get("Match Date") or sl.get("match_date") or "", lg.get("IST Time") or "")


def _index_results(res_rows: list) -> tuple[dict, dict]:
    seen, by_gid, by_pair = set(), {}, {}
    for r in res_rows:
        mid = str(r.get("MatchID") or "").strip()
        ts = int(r.get("Timestamp") or 0)
        hn, an = norm_player(str(r.get("HomeTeam") or "")), norm_player(str(r.get("AwayTeam") or ""))
        if not ts or not hn or not an:
            continue
        k = (mid, ts, hn, an) if mid else (ts, hn, an)
        if k in seen:
            continue
        seen.add(k)
        if mid and mid != "0":
            by_gid.setdefault(mid, []).append(r)
        by_pair.setdefault((hn, an), []).append(r)
    return by_gid, by_pair


def _find_exact_result(gid: str, h_name: str, a_name: str, target_ts: int, league: str, by_gid: dict, by_pair: dict):
    hn, an = norm_player(h_name), norm_player(a_name)
    gid_s = str(gid or "").strip()
    if gid_s and gid_s in by_gid:
        for r in by_gid[gid_s]:
            r_hn, r_an = norm_player(str(r.get("HomeTeam") or "")), norm_player(str(r.get("AwayTeam") or ""))
            r_ts = int(r.get("Timestamp") or 0)
            if target_ts > 0 and r_ts > 0 and (r_ts - target_ts < -3600 or r_ts - target_ts > 10800):
                continue
            if r_hn == hn and r_an == an:
                return r, int(r["HomeSets"]), int(r["AwaySets"])
            if r_hn == an and r_an == hn:
                return r, int(r["AwaySets"]), int(r["HomeSets"])

    if target_ts <= 0 or not hn or not an:
        return None

    same_cands = []
    for r in by_pair.get((hn, an), []):
        dt = int(r.get("Timestamp") or 0) - target_ts
        if -1200 <= dt <= 4500:
            s_sc = _series_match_score(league, str(r.get("League") or ""))
            if s_sc == 0 and abs(dt) > 900:
                continue
            same_cands.append((-s_sc, abs(dt), r))
    if same_cands:
        same_cands.sort(key=lambda x: (x[0], x[1]))
        best = same_cands[0][2]
        return best, int(best["HomeSets"]), int(best["AwaySets"])

    rev_cands = []
    for r in by_pair.get((an, hn), []):
        dt = int(r.get("Timestamp") or 0) - target_ts
        if -900 <= dt <= 2700:
            s_sc = _series_match_score(league, str(r.get("League") or ""))
            if s_sc >= 1:
                rev_cands.append((-s_sc, abs(dt), r))
    if rev_cands:
        rev_cands.sort(key=lambda x: (x[0], x[1]))
        best = rev_cands[0][2]
        return best, int(best["AwaySets"]), int(best["HomeSets"])
    return None


def _eval_leg(outcome_lbl: str, hs: int, as_: int) -> str:
    diff = hs - as_
    if outcome_lbl == "Home ML": return "Won" if diff > 0 else "Lost"
    if outcome_lbl == "Away ML": return "Won" if diff < 0 else "Lost"
    if outcome_lbl == "Home -1.5 Sets": return "Won" if diff >= 2 else "Lost"
    if outcome_lbl == "Away -1.5 Sets": return "Won" if diff <= -2 else "Lost"
    if outcome_lbl == "Home +1.5 Sets": return "Won" if diff >= -1 else "Lost"
    if outcome_lbl == "Away +1.5 Sets": return "Won" if diff <= 1 else "Lost"
    if outcome_lbl == "Home +2.5 Sets": return "Won" if diff >= -2 else "Lost"
    if outcome_lbl == "Away +2.5 Sets": return "Won" if diff <= 2 else "Lost"
    if outcome_lbl == "Over 3.5 Sets": return "Won" if (hs + as_) >= 4 else "Lost"
    if outcome_lbl == "Under 3.5 Sets": return "Won" if (hs + as_) <= 3 else "Lost"
    return "Pending"


def _slip_engine(sl: dict) -> str:
    t = str(sl.get("slip_title") or "").upper()
    if "E1 SAFE" in t or "SAFE" in t:
        return "SAFE"
    if "E2 MID" in t or "MID" in t:
        return "MID"
    return "VALUE"


def auto_grade_all(fresh_rows: list[dict], base_url: str, reverify_all: bool = False) -> list[dict]:
    all_db_matches = [m for r in db_mod.get_all_matches() if (m := db_mod.get_match_by_id(r[0]))]
    db_by_mid = {m["id"]: m for m in all_db_matches}
    db_by_gid = {str(m["game_id"]): m for m in all_db_matches if m.get("game_id")}
    all_slips = db_mod.get_slips(None) or []

    now_utc = datetime.now(timezone.utc)
    fetched_days = {(now_utc - timedelta(days=d)).strftime("%Y-%m-%d") for d in (2, 1, 0)}
    res_rows = list(fresh_rows)

    cutoff_ts = int((now_utc - timedelta(days=10 if reverify_all else 7)).timestamp())
    extra_days = set()
    for sl in all_slips:
        if not reverify_all and sl.get("result") in ("Won", "Lost"):
            continue
        for lg in (sl.get("legs") or []):
            lts = _resolve_leg_start_ts(lg, sl, db_by_mid, db_by_gid)
            if lts >= cutoff_ts:
                ud_dt = datetime.fromtimestamp(lts, tz=timezone.utc)
                for off in (-1, 0, 1):
                    ud = (ud_dt + timedelta(days=off)).strftime("%Y-%m-%d")
                    if ud not in fetched_days and ud <= now_utc.strftime("%Y-%m-%d"):
                        extra_days.add(ud)

    for ud in sorted(extra_days):
        try:
            res_rows.extend(fetch_1xlite_results_for_utc_day(ud, base_url=base_url))
            fetched_days.add(ud)
        except Exception as e:
            print(f"[Grader] Extra UTC day {ud} fetch failed: {e}")

    by_gid, by_pair = _index_results(res_rows)

    for m in all_db_matches:
        m_ts = int(m.get("start_ts") or 0)
        if m_ts <= 0 or (not reverify_all and m.get("status") == "Finished"):
            continue
        if datetime.fromtimestamp(m_ts, tz=timezone.utc).strftime("%Y-%m-%d") not in fetched_days:
            continue
        hit = _find_exact_result(str(m.get("game_id") or ""), m["home_team"], m["away_team"], m_ts, str(m.get("league") or ""), by_gid, by_pair)
        if hit:
            _, hs, as_ = hit
            sc_txt = f"{hs}:{as_}"
            if m.get("actual_score") != sc_txt or m.get("status") != "Finished":
                db_mod.update_match_result(m["id"], sc_txt, "Finished")

    newly_settled = []
    for sl in all_slips:
        prev_res = sl.get("result", "Pending")
        if not reverify_all and prev_res in ("Won", "Lost"):
            continue
        legs = sl.get("legs") or []
        leg_statuses, touched = [], False

        for lg in legs:
            leg_ts = _resolve_leg_start_ts(lg, sl, db_by_mid, db_by_gid)
            if leg_ts > 0:
                lg["Start TS"] = leg_ts
            if leg_ts <= 0 or datetime.fromtimestamp(leg_ts, tz=timezone.utc).strftime("%Y-%m-%d") not in fetched_days:
                leg_statuses.append(lg.get("Leg Result", "Pending"))
                continue

            touched = True
            parts = str(lg.get("Match") or "").split(" vs ", 1)
            hit = _find_exact_result(str(lg.get("Game ID") or ""), parts[0], parts[1] if len(parts) > 1 else "", leg_ts, str(lg.get("League") or ""), by_gid, by_pair)
            if hit:
                r_row, hs, as_ = hit
                st_res = _eval_leg(lg["Outcome"], hs, as_)
                lg["Actual Score"], lg["Leg Result"] = f"{hs}:{as_}", st_res
                lg["Result Time"] = datetime.fromtimestamp(int(r_row["Timestamp"]), tz=timezone.utc).astimezone(IST).strftime("%H:%M IST")
            elif reverify_all:
                st_res = "Pending"
                lg["Leg Result"] = "Pending"
                lg.pop("Actual Score", None)
            else:
                st_res = lg.get("Leg Result", "Pending")
            leg_statuses.append(st_res)

        if not touched:
            continue

        if "Lost" in leg_statuses:
            slip_res, payout, net = "Lost", 0.0, -float(sl["stake"])
        elif leg_statuses and all(x == "Won" for x in leg_statuses):
            slip_res = "Won"
            payout = round(float(sl["stake"]) * float(sl["combined_odds"]), 2)
            net = round(payout - float(sl["stake"]), 2)
        else:
            slip_res, payout, net = "Pending", 0.0, 0.0

        db_mod.update_slip_grade(sl["id"], legs, slip_res, payout, net)
        if slip_res in ("Won", "Lost") and prev_res != slip_res:
            sl_copy = dict(sl)
            sl_copy.update({"legs": legs, "result": slip_res, "payout": payout, "net_profit": net})
            newly_settled.append(sl_copy)

    print(f"[Grader] Checked {len(fetched_days)} UTC days | Newly settled: {len(newly_settled)}")
    return newly_settled


# =====================================================================
# 3. HEADLESS SCAN + ODDS REFRESH + LIVE PLAYER DETECTION
# =====================================================================
def _has_handicap_odds(bookie: dict) -> bool:
    return bool(bookie) and any(("+2.5" in k or "+1.5" in k) and float(v or 0.0) > 1.01 for k, v in bookie.items())


def run_headless_scan(
    base_url: str,
    lead_mins: int,
    window_hrs: float,
    max_gap: int,
    fresh_rows: list[dict],
    open_odds_store: dict,
) -> tuple[int, int, int, set[str]]:
    live_games, line_games = fetch_1xlite_live_and_line_tt(base_url, headless=True)

    live_players = set()
    for lg in (live_games or []):
        for k in ("home_team", "away_team"):
            pn = norm_player(str(lg.get(k) or ""))
            if pn:
                live_players.add(pn)

    selected, f_stats = filter_immediate_next_window(
        live_games, line_games,
        window_hours=window_hrs, lead_minutes=lead_mins, max_gap=max_gap,
        existing_game_ids=db_mod.get_existing_game_ids(),
        existing_keys=db_mod.get_existing_match_keys(),
    )

    clean_sel = [g for g in selected if not _is_banned_league(g.get("league", ""))]

    scraped_ok, just_scraped_mids = 0, set()
    for g in clean_sel:
        h_prev = extract_player_last5_from_results(fresh_rows, g["home_team"], g["start_ts"], 5)
        a_prev = extract_player_last5_from_results(fresh_rows, g["away_team"], g["start_ts"], 5)
        mid = db_mod.save_match(
            g["game_id"], g["start_ts"], g["ist_time"], g["match_date"],
            g["league"], g["best_of"], g["home_team"], g["away_team"],
            h_prev, a_prev, odds_url=g["url"],
        )
        just_scraped_mids.add(int(mid))
        try:
            odds = scrape_1xlite_tt_odds(g["url"], g["home_team"], g["away_team"], headless=True)
        except Exception:
            odds = {}
        if odds:
            _record_opening_odds(open_odds_store, mid, odds)
            _update_clv_closing(mid, odds)
            db_mod.update_bookie_odds(mid, odds)
            scraped_ok += 1

    now_ts = int(datetime.now(timezone.utc).timestamp())
    now_ist = datetime.now(IST)
    dates_check = [now_ist.strftime("%Y-%m-%d"), (now_ist + timedelta(days=1)).strftime("%Y-%m-%d")]
    min_start_ts = now_ts + max(180, int(lead_mins) * 60)
    full_horizon = now_ts + int(window_hrs * 3600)

    refresh_cands, seen_ref = [], set()
    for d_str in dates_check:
        for r in db_mod.get_matches_by_date(d_str):
            mid = int(r[0])
            if mid in just_scraped_mids or mid in seen_ref:
                continue
            seen_ref.add(mid)
            m = db_mod.get_match_by_id(mid)
            if not m or not m.get("odds_url"):
                continue
            st_ts = int(m.get("start_ts") or 0)
            if st_ts < min_start_ts or st_ts > full_horizon:
                continue
            if int(m.get("best_of") or 5) != 5 or _is_banned_league(m.get("league", "")):
                continue
            bookie = m.get("bookie_odds") or {}
            _record_opening_odds(open_odds_store, mid, bookie)
            refresh_cands.append((0 if not _has_handicap_odds(bookie) else 1, st_ts, m))

    refresh_cands.sort(key=lambda x: (x[0], x[1]))
    refreshed_ok = 0
    for _, _, m in refresh_cands[:25]:
        try:
            fresh_odds = scrape_1xlite_tt_odds(m["odds_url"], m["home_team"], m["away_team"], headless=True)
            if fresh_odds:
                _record_opening_odds(open_odds_store, m["id"], fresh_odds)
                _update_clv_closing(m["id"], fresh_odds)
                db_mod.update_bookie_odds(m["id"], fresh_odds)
                refreshed_ok += 1
        except Exception:
            pass

    print(f"[Scan] Window: {f_stats.get('window_str')} | New: {len(clean_sel)} (Odds: {scraped_ok}) | Refreshed: {refreshed_ok} | Live Players: {len(live_players)}")
    return len(clean_sel), scraped_ok, refreshed_ok, live_players


# =====================================================================
# 4. UNIFIED 3-ENGINE EVALUATOR (SAFE + MID + VALUE)
# =====================================================================
def _extract_model_markets(oo: dict, tag: str) -> dict[str, dict]:
    out = {}
    std_key = f"{tag.lower()}_std"
    for item in (oo.get("markets") or []):
        lbl = item.get("outcome")
        if lbl in ALL8_OUTCOMES:
            std_val = item.get(std_key)
            if std_val is None:
                std_val = item.get("std", 0.0)
            out[lbl] = {
                "u_key": item["u_key"],
                "market": item["market"],
                "prob_pct": float(item["prob_pct"]),
                "std": float(std_val or 0.0),
            }
    return out


def _get_used_matches_and_pending_players() -> tuple[set[int], set[str], set[str]]:
    used_mids, used_gids, pending_players = set(), set(), set()
    for sl in (db_mod.get_slips(None) or []):
        is_pending = sl.get("result") not in ("Won", "Lost")
        for lg in (sl.get("legs") or []):
            try:
                mid = int(lg.get("Match ID") or 0)
                if mid > 0:
                    used_mids.add(mid)
            except Exception:
                pass
            gid = str(lg.get("Game ID") or "").strip()
            if gid:
                used_gids.add(gid)
            if is_pending:
                for raw_p in str(lg.get("Match") or "").split(" vs ", 1):
                    pn = norm_player(raw_p)
                    if pn:
                        pending_players.add(pn)
    return used_mids, used_gids, pending_players


def build_3engine_picks(
    lead_mins: int,
    window_hrs: float,
    open_odds_store: dict,
    tracker: IntradayStateTracker,
    live_players: set[str],
) -> tuple[list[dict], list[dict]]:
    now_ist = datetime.now(IST)
    dates_check = [now_ist.strftime("%Y-%m-%d"), (now_ist + timedelta(days=1)).strftime("%Y-%m-%d")]
    now_ts = int(datetime.now(timezone.utc).timestamp())
    min_start_ts = now_ts + max(180, int(lead_mins) * 60)
    max_start_ts = now_ts + int(window_hrs * 3600)

    used_mids, used_gids, pending_players = _get_used_matches_and_pending_players()
    seen_mids, ready_picks, recheck_picks = set(), [], []
    counts = {"SAFE": 0, "MID": 0, "VALUE": 0}

    for d_str in dates_check:
        for r in db_mod.get_matches_by_date(d_str):
            mid = int(r[0])
            if mid in seen_mids:
                continue
            seen_mids.add(mid)
            m = db_mod.get_match_by_id(mid)
            if not m:
                continue
            st_ts = int(m.get("start_ts") or 0)
            if st_ts < min_start_ts or st_ts > max_start_ts:
                continue
            bookie = m.get("bookie_odds") or {}
            if not bookie or int(m.get("best_of") or 5) != 5 or _is_banned_league(m.get("league", "")):
                continue

            gid_s = str(m.get("game_id") or "").strip()
            if mid in used_mids or (gid_s and gid_s in used_gids):
                continue

            h_norm, a_norm = norm_player(m["home_team"]), norm_player(m["away_team"])
            if h_norm in pending_players or a_norm in pending_players:
                continue

            # Run all 6 clean models (V18–V23) once per match
            model_mkts = {}
            is_blacklisted = False
            for tag, (eng, _, fn_name) in ENGINES.items():
                oo = getattr(eng, fn_name)(m)
                meta = oo.get("meta") or {}
                if int(meta.get("is_bo7", 0)) == 1 or meta.get("is_blacklisted"):
                    is_blacklisted = True
                    break
                model_mkts[tag] = _extract_model_markets(oo, tag)
            if is_blacklisted:
                continue

            # ---------------------------------------------------------
            # ENGINE 3: VALUE (2.00–2.45x | HBC 6M Tier C | 3.5%)
            # ---------------------------------------------------------
            best_val = None
            h_sess = tracker.get_session_hist(h_norm, st_ts, SESSION_GAP_MINS)
            a_sess = tracker.get_session_hist(a_norm, st_ts, SESSION_GAP_MINS)
            is_sym = (len(h_sess) == 0) == (len(a_sess) == 0)

            if is_sym:
                h_ls = tracker.last_score.get(h_norm, (0, 0))
                a_ls = tracker.last_score.get(a_norm, (0, 0))
                h_rest = (st_ts - tracker.last_ts[h_norm]) / 60.0 if h_norm in tracker.last_ts else 999.0
                a_rest = (st_ts - tracker.last_ts[a_norm]) / 60.0 if a_norm in tracker.last_ts else 999.0
                avg_chaos = tracker.get_avg_chaos(h_norm, a_norm)
                hr_ist = datetime.fromtimestamp(st_ts, tz=IST).hour

                for out_lbl in VALUE_OUTCOMES:
                    if any(out_lbl not in model_mkts[t] for t in ENGINES):
                        continue
                    ref = model_mkts["V22"][out_lbl]
                    u_key = ref["u_key"]
                    b_odd = round(float(bookie.get(u_key, 0.0) or 0.0), 2)
                    if not (2.00 <= b_odd <= 2.45):
                        continue
                    drift = _get_odds_drift(open_odds_store, mid, u_key, b_odd)
                    if drift > 0.00:
                        continue

                    e5_p = [model_mkts[t][out_lbl]["prob_pct"] / 100.0 for t in ELITE5]
                    i3_p = [model_mkts[t][out_lbl]["prob_pct"] / 100.0 for t in INDEP3]
                    avg_p = float(np.mean(e5_p))
                    avg_ev = (avg_p * b_odd - 1.0) * 100.0
                    min_e5_ev = (min(e5_p) * b_odd - 1.0) * 100.0
                    std_i3 = float(np.std(i3_p)) * 100.0
                    if not (5.0 <= avg_ev <= 22.0) or min_e5_ev < 2.0 or std_i3 > 3.0:
                        continue

                    is_h = out_lbl.startswith("Home")
                    opp_sess = a_sess if is_h else h_sess
                    opp_ls = a_ls if is_h else h_ls
                    bp_rest = h_rest if is_h else a_rest

                    is_p15 = "+1.5" in out_lbl
                    opp_5set = (sum(opp_ls) == 5)
                    low_chaos = (avg_chaos <= 0.23)
                    if not (is_p15 or opp_5set or low_chaos):
                        continue

                    opp_not_ll = (opp_sess != "LL")
                    opp_swept_win = (opp_ls == (3, 0))
                    r1 = is_sym and opp_not_ll and (bp_rest >= MIN_REST_MINS)
                    r6 = is_sym and opp_not_ll and (std_i3 <= 2.5) and (not opp_swept_win)
                    r5 = is_sym and opp_not_ll and (std_i3 <= 2.5) and (b_odd > 2.12) and (not (6 <= hr_ist < 12))
                    hits = int(r1) + int(r6) + int(r5)
                    if hits < 2:
                        continue

                    in_h = (avg_ev <= 22.0) and (std_i3 <= 1.5) and (out_lbl != "Home ML")
                    in_b = (avg_ev <= 22.0) and (std_i3 <= 1.5) and (hits == 3)
                    in_c = (avg_ev <= 22.0) and (std_i3 <= 1.0) and (hits == 3)
                    preset_cnt = int(in_h) + int(in_b) + int(in_c)
                    if preset_cnt < 2:
                        continue

                    presets_str = "+".join(p for p, ok in (("H", in_h), ("B", in_b), ("C", in_c)) if ok)
                    cand = {
                        "engine": "VALUE",
                        "strat_label": f"🏆 E3 VALUE HBC ({presets_str})",
                        "models_used": list(ELITE5),
                        "detail": f"HBC {presets_str} | Std {std_i3:.2f}%",
                        "Pick Key": f"E3VAL|{mid}|{u_key}",
                        "U Key": u_key, "Match ID": mid, "Game ID": gid_s,
                        "Start TS": st_ts, "Match Date": m["match_date"],
                        "IST Time": m["ist_time"], "League": m["league"],
                        "Match": f"{m['home_team']} vs {m['away_team']}",
                        "Home Norm": h_norm, "Away Norm": a_norm,
                        "Market": ref["market"], "Outcome": out_lbl,
                        "Bookie Odds": b_odd, "Fair Odds": round(1.0 / max(avg_p, 0.01), 2),
                        "Avg Prob": round(avg_p * 100.0, 2), "EV %": round(avg_ev, 2),
                        "Model Probs": {t: round(model_mkts[t][out_lbl]["prob_pct"], 1) for t in ELITE5},
                        "URL": m.get("odds_url", ""),
                        "recheck_ist": datetime.fromtimestamp(max(st_ts - 600, 0), tz=IST).strftime("%H:%M IST"),
                    }
                    if best_val is None or cand["EV %"] > best_val["EV %"]:
                        best_val = cand

            # ---------------------------------------------------------
            # ENGINE 1: SAFE (1.15–1.30x | V18+V22 | 7.0%)
            # ---------------------------------------------------------
            best_safe = None
            if best_val is None:
                for out_lbl in ALL8_OUTCOMES:
                    if out_lbl not in model_mkts["V18"] or out_lbl not in model_mkts["V22"]:
                        continue
                    ref = model_mkts["V22"][out_lbl]
                    u_key = ref["u_key"]
                    b_odd = round(float(bookie.get(u_key, 0.0) or 0.0), 2)
                    if not (1.15 <= b_odd <= 1.30):
                        continue
                    if _get_odds_drift(open_odds_store, mid, u_key, b_odd) >= 0.05:
                        continue

                    p18, s18 = model_mkts["V18"][out_lbl]["prob_pct"], model_mkts["V18"][out_lbl]["std"]
                    p22, s22 = model_mkts["V22"][out_lbl]["prob_pct"], model_mkts["V22"][out_lbl]["std"]
                    if s18 > 0.017 or s22 > 0.017 or p18 < 85.0 or p22 < 85.0:
                        continue
                    if abs(p18 - p22) > 1.0:
                        continue

                    ev18 = ((p18 / 100.0) * b_odd - 1.0) * 100.0
                    ev22 = ((p22 / 100.0) * b_odd - 1.0) * 100.0
                    if not (2.5 <= ev18 <= 10.0) or not (2.5 <= ev22 <= 10.0):
                        continue

                    avg_p = 0.5 * (p18 + p22)
                    avg_ev = 0.5 * (ev18 + ev22)
                    cand = {
                        "engine": "SAFE",
                        "strat_label": "🛡️ E1 SAFE (V18+V22)",
                        "models_used": ["V18", "V22"],
                        "detail": f"Gap {abs(p18-p22):.2f}% | MaxStd {max(s18,s22):.4f}",
                        "Pick Key": f"E1SAFE|{mid}|{u_key}",
                        "U Key": u_key, "Match ID": mid, "Game ID": gid_s,
                        "Start TS": st_ts, "Match Date": m["match_date"],
                        "IST Time": m["ist_time"], "League": m["league"],
                        "Match": f"{m['home_team']} vs {m['away_team']}",
                        "Home Norm": h_norm, "Away Norm": a_norm,
                        "Market": ref["market"], "Outcome": out_lbl,
                        "Bookie Odds": b_odd, "Fair Odds": round(100.0 / max(avg_p, 1.0), 2),
                        "Avg Prob": round(avg_p, 2), "EV %": round(avg_ev, 2),
                        "Model Probs": {"V18": round(p18, 1), "V22": round(p22, 1)},
                        "URL": m.get("odds_url", ""),
                        "recheck_ist": datetime.fromtimestamp(max(st_ts - 600, 0), tz=IST).strftime("%H:%M IST"),
                    }
                    if best_safe is None or cand["EV %"] > best_safe["EV %"]:
                        best_safe = cand

            # ---------------------------------------------------------
            # ENGINE 2: MID (1.31–1.45x | V19+V20+V21+V22 | 4.0%)
            # ---------------------------------------------------------
            best_mid = None
            if best_val is None and best_safe is None:
                mid_models = ("V19", "V20", "V21", "V22")
                for out_lbl in ALL8_OUTCOMES:
                    if any(out_lbl not in model_mkts[t] for t in mid_models):
                        continue
                    ref = model_mkts["V22"][out_lbl]
                    u_key = ref["u_key"]
                    b_odd = round(float(bookie.get(u_key, 0.0) or 0.0), 2)
                    if not (1.31 <= b_odd <= 1.45):
                        continue
                    if _get_odds_drift(open_odds_store, mid, u_key, b_odd) >= 0.05:
                        continue

                    probs, evs, ok = [], [], True
                    for t in mid_models:
                        pt = model_mkts[t][out_lbl]["prob_pct"]
                        st = model_mkts[t][out_lbl]["std"]
                        evt = ((pt / 100.0) * b_odd - 1.0) * 100.0
                        if pt < 65.0 or (st > 0.0 and st > 0.020) or not (3.0 <= evt <= 15.0):
                            ok = False
                            break
                        probs.append(pt)
                        evs.append(evt)
                    if not ok or (max(probs) - min(probs)) > 2.0:
                        continue

                    avg_p = float(np.mean(probs))
                    avg_ev = float(np.mean(evs))
                    cand = {
                        "engine": "MID",
                        "strat_label": "⚡ E2 MID (V19-V22)",
                        "models_used": list(mid_models),
                        "detail": f"Gap {max(probs)-min(probs):.2f}%",
                        "Pick Key": f"E2MID|{mid}|{u_key}",
                        "U Key": u_key, "Match ID": mid, "Game ID": gid_s,
                        "Start TS": st_ts, "Match Date": m["match_date"],
                        "IST Time": m["ist_time"], "League": m["league"],
                        "Match": f"{m['home_team']} vs {m['away_team']}",
                        "Home Norm": h_norm, "Away Norm": a_norm,
                        "Market": ref["market"], "Outcome": out_lbl,
                        "Bookie Odds": b_odd, "Fair Odds": round(100.0 / max(avg_p, 1.0), 2),
                        "Avg Prob": round(avg_p, 2), "EV %": round(avg_ev, 2),
                        "Model Probs": {t: round(model_mkts[t][out_lbl]["prob_pct"], 1) for t in mid_models},
                        "URL": m.get("odds_url", ""),
                        "recheck_ist": datetime.fromtimestamp(max(st_ts - 600, 0), tz=IST).strftime("%H:%M IST"),
                    }
                    if best_mid is None or cand["EV %"] > best_mid["EV %"]:
                        best_mid = cand

            chosen = best_val or best_safe or best_mid
            if chosen is not None:
                counts[chosen["engine"]] += 1
                if chosen["engine"] == "VALUE" and ((h_norm in live_players) or (a_norm in live_players)):
                    recheck_picks.append(chosen)
                else:
                    ready_picks.append(chosen)

    ready_picks.sort(key=lambda x: (ENGINE_PRIO[x["engine"]], -x["EV %"]))
    recheck_picks.sort(key=lambda x: x["Start TS"])
    print(f"[Pool] Ready -> SAFE:{counts['SAFE']} | MID:{counts['MID']} | VALUE:{counts['VALUE']} | Watchlist:{len(recheck_picks)}")
    return ready_picks, recheck_picks


def _try_booking_code(base_url: str, lg: dict) -> str:
    url = lg.get("URL") or ""
    if not url:
        return ""
    parts = lg["Match"].split(" vs ", 1)
    try:
        _, meta_map = scrape_1xlite_tt_odds_with_meta(url, parts[0], parts[1] if len(parts) > 1 else "", headless=True)
        ev = meta_map.get(lg["U Key"])
        if not ev:
            return ""
        code, _ = create_1xlite_booking_code(base_url, [ev])
        return str(code or "").strip()
    except Exception:
        return ""


def _calc_board(slips: list[dict]) -> dict:
    won = [s for s in slips if s.get("result") == "Won"]
    lost = [s for s in slips if s.get("result") == "Lost"]
    pend = [s for s in slips if s.get("result") not in ("Won", "Lost")]
    settled = won + lost
    staked = sum(float(s.get("stake") or 0.0) for s in settled)
    net = sum(float(s.get("net_profit") or 0.0) for s in settled)
    return {
        "total": len(slips), "pending": len(pend),
        "won": len(won), "lost": len(lost), "settled": len(settled),
        "wr": (len(won) / len(settled) * 100.0) if settled else 0.0,
        "staked": staked, "net": net,
        "roi": (net / staked * 100.0) if staked > 0 else 0.0,
    }


def _scoreboards(today_date: str):
    all_slips = db_mod.get_slips(None) or []
    today_slips = [s for s in all_slips if str(s.get("match_date") or "") == today_date]
    by_eng = {e: _calc_board([s for s in all_slips if _slip_engine(s) == e]) for e in ("SAFE", "MID", "VALUE")}
    pend = sorted([s for s in all_slips if s.get("result") not in ("Won", "Lost")], key=lambda x: int(x.get("id") or 0), reverse=True)
    settled = sorted([s for s in all_slips if s.get("result") in ("Won", "Lost")], key=lambda x: int(x.get("id") or 0), reverse=True)
    return _calc_board(all_slips), _calc_board(today_slips), by_eng, pend, settled


def _wallet_snapshot(start_bankroll: float, sb_all: dict, pending_slips: list[dict]) -> dict:
    equity = max(500.0, round(start_bankroll + float(sb_all["net"]), 2))
    locked = round(sum(float(s.get("stake") or 0.0) for s in pending_slips), 2)
    free_cash = round(max(0.0, equity - locked), 2)
    stakes = {
        e: max(50.0, round((equity * pct) / 5.0) * 5.0)
        for e, pct in STAKE_PCT.items()
    }
    return {
        "equity": equity,
        "locked": locked,
        "free_cash": free_cash,
        "stakes": stakes,
        "scan_cap": round(equity * 0.40, 0),
    }


def _fmt_scoreboard_tg(wallet: dict, sb_all: dict, sb_today: dict, by_eng: dict) -> str:
    st = wallet["stakes"]
    return "\n".join([
        f"💼 <b>Bankroll:</b> <b>₹{wallet['equity']:,.0f}</b> <i>(Free: ₹{wallet['free_cash']:,.0f} | Locked: ₹{wallet['locked']:,.0f})</i>",
        f"📊 <b>Record:</b> {sb_all['won']}W - {sb_all['lost']}L ({sb_all['wr']:.1f}%) | <b>Pending:</b> {sb_all['pending']}",
        f"📈 <b>Net Profit:</b> <b>₹{sb_all['net']:+,.0f}</b> ({sb_all['roi']:+.1f}% ROI) | <b>Today:</b> ₹{sb_today['net']:+,.0f}",
        f"💵 <b>Next Stakes:</b> Safe ₹{st['SAFE']:,.0f} | Mid ₹{st['MID']:,.0f} | Val ₹{st['VALUE']:,.0f}",
    ])


def _fmt_pending_tg(pend: list[dict]) -> str:
    if not pend:
        return ""
    lines = ["", f"⏳ <b>PENDING SLIPS ({len(pend)}):</b>"]
    for sl in pend:
        stake = float(sl.get("stake") or 0.0)
        odds = float(sl.get("combined_odds") or 0.0)
        lg = (sl.get("legs") or [{}])[0]
        match_name = html.escape(str(lg.get("Match") or "-"))
        outcome = html.escape(str(lg.get("Outcome") or "-"))
        ist_time = html.escape(str(lg.get("IST Time") or ""))
        lines.append(
            f"• <b>#{sl['id']}</b> | {match_name}\n"
            f"  🎯 <b>{outcome}</b> @ <code>{odds}x</code> | 💵 <b>₹{stake:,.0f}</b> | ⏰ {ist_time}"
        )
    return "\n".join(lines)


def _export_reports(date_str: str, slot_str: str, wallet: dict, sb_all: dict, sb_today: dict, by_eng: dict, pend: list, settled: list):
    os.makedirs(os.path.dirname(DASHBOARD_JSON_PATH), exist_ok=True)
    with open(DASHBOARD_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "updated_at": f"{date_str} {slot_str}",
            "strategy": "3engine_balanced_v18_v23",
            "bankroll": wallet["equity"], "locked_stake": wallet["locked"], "free_cash": wallet["free_cash"],
            "scoreboard": {"all": sb_all, "today": sb_today, "engines": by_eng},
            "pending": pend, "history": settled,
        }, f, indent=2, default=str)

    st = wallet["stakes"]
    md = [
        "# 🏆 3-Engine Balanced TT Sniper Report (V18–V23)",
        f"**Last Run:** `{date_str} {slot_str}` | **Bankroll:** `₹{wallet['equity']:,.0f}` | **Stakes:** Safe `₹{st['SAFE']:,.0f}` / Mid `₹{st['MID']:,.0f}` / Value `₹{st['VALUE']:,.0f}`",
        "",
        "| Scope | Total | Pending | Record (W-L) | Win Rate | Net Profit (₹) | ROI % |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **🛡️ E1 Safe (7%)** | {by_eng['SAFE']['total']} | {by_eng['SAFE']['pending']} | {by_eng['SAFE']['won']}W - {by_eng['SAFE']['lost']}L | {by_eng['SAFE']['wr']:.1f}% | ₹{by_eng['SAFE']['net']:+,.0f} | {by_eng['SAFE']['roi']:+.2f}% |",
        f"| **⚡ E2 Mid (4%)** | {by_eng['MID']['total']} | {by_eng['MID']['pending']} | {by_eng['MID']['won']}W - {by_eng['MID']['lost']}L | {by_eng['MID']['wr']:.1f}% | ₹{by_eng['MID']['net']:+,.0f} | {by_eng['MID']['roi']:+.2f}% |",
        f"| **🏆 E3 Value (3.5%)** | {by_eng['VALUE']['total']} | {by_eng['VALUE']['pending']} | {by_eng['VALUE']['won']}W - {by_eng['VALUE']['lost']}L | {by_eng['VALUE']['wr']:.1f}% | ₹{by_eng['VALUE']['net']:+,.0f} | {by_eng['VALUE']['roi']:+.2f}% |",
        f"| **Today ({date_str})** | {sb_today['total']} | {sb_today['pending']} | {sb_today['won']}W - {sb_today['lost']}L | {sb_today['wr']:.1f}% | ₹{sb_today['net']:+,.0f} | {sb_today['roi']:+.2f}% |",
        f"| **💰 Combined Total** | {sb_all['total']} | {sb_all['pending']} | {sb_all['won']}W - {sb_all['lost']}L | {sb_all['wr']:.1f}% | ₹{sb_all['net']:+,.0f} | {sb_all['roi']:+.2f}% |",
    ]
    with open(SUMMARY_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def cancel_slips_by_ids(raw_ids: str) -> list[int]:
    ids = [int(tok) for tok in re.split(r"[,\s]+", str(raw_ids or "").strip()) if tok.isdigit()]
    if not ids:
        return []
    deleted = []
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.cursor()
        for sid in sorted(set(ids)):
            cur.execute("DELETE FROM slips WHERE id = ?", (sid,))
            if cur.rowcount > 0:
                deleted.append(sid)
        conn.commit()
    finally:
        conn.close()
    print(f"[Cancel] Deleted slip IDs: {deleted}")
    return deleted


def main():
    db_mod.init_db()
    _init_clv_table()

    run_mode = str(os.getenv("RUN_MODE", "scan_and_grade")).strip().lower()
    base_url = str(os.getenv("BASE_URL", "")).strip() or DEFAULT_BASE_URL
    lead_mins = _env_int("LEAD_MINS", 15)
    window_hrs = _env_float("WINDOW_HRS", 3.0)
    max_gap = _env_int("MAX_GAP", 1)
    start_bankroll = _env_float("START_BANKROLL", 5800.0)
    notify_empty = _env_bool("NOTIFY_IF_EMPTY", True)
    reverify_all = (run_mode == "reverify_and_grade") or _env_bool("REVERIFY_ALL", False)

    now_ist = datetime.now(IST)
    date_str = now_ist.strftime("%Y-%m-%d")
    slot_str = now_ist.strftime("%I:%M %p IST")

    # 0. OPTIONAL: CANCEL SKIPPED SLIPS
    cancel_raw = str(os.getenv("CANCEL_SLIP_IDS", "")).strip()
    cancelled_ids = cancel_slips_by_ids(cancel_raw) if cancel_raw else []
    if cancelled_ids or run_mode == "cancel_only":
        sb_all, sb_today, by_eng, pend, settled = _scoreboards(date_str)
        wallet = _wallet_snapshot(start_bankroll, sb_all, pend)
        if cancelled_ids:
            ids_txt = ", ".join(f"#{x}" for x in cancelled_ids)
            send_telegram(
                f"🗑️ <b>CANCELLED SLIP(S): {ids_txt}</b> <i>({slot_str})</i>\n"
                "━━━━━━━━━━━━━━━━━━━━\n"
                + _fmt_scoreboard_tg(wallet, sb_all, sb_today, by_eng)
                + _fmt_pending_tg(pend)
            )
        if run_mode == "cancel_only":
            _export_reports(date_str, slot_str, wallet, sb_all, sb_today, by_eng, pend, settled)
            return

    open_odds_store = _load_opening_odds()
    fresh_rows, tracker = load_and_sync_all_states(base_url)

    # 1. AUTO-GRADE FIRST
    newly_settled = auto_grade_all(fresh_rows, base_url, reverify_all=reverify_all)
    sb_all, sb_today, by_eng, pend, settled = _scoreboards(date_str)
    wallet = _wallet_snapshot(start_bankroll, sb_all, pend)

    if newly_settled or run_mode in ("reverify_and_grade", "grade_only"):
        lines = [
            f"🏁 <b>RESULT UPDATE</b> <i>({slot_str})</i>",
            "━━━━━━━━━━━━━━━━━━━━",
        ]
        for sl in newly_settled:
            icon = "✅ WON" if sl["result"] == "Won" else "❌ LOST"
            lines.append(f"<b>{icon} #{sl['id']}</b>  •  <b>₹{sl['net_profit']:+,.0f}</b> <i>({sl['combined_odds']}x)</i>")
            for lg in (sl.get("legs") or []):
                lines.append(f"↳ {html.escape(str(lg['Match']))} (<code>{html.escape(str(lg.get('Actual Score', '-')))}</code>)")
        lines.append("")
        lines.append(_fmt_scoreboard_tg(wallet, sb_all, sb_today, by_eng))
        if pend:
            lines.append(_fmt_pending_tg(pend))
        send_telegram("\n".join(lines))

    # 2. SCAN & PLACE ACROSS ALL 3 ENGINES
    new_locked, recheck_sent = [], 0
    if run_mode not in ("grade_only", "reverify_and_grade"):
        scanned_n, _, refreshed_n, live_players = run_headless_scan(
            base_url, lead_mins, window_hrs, max_gap, fresh_rows, open_odds_store
        )
        _save_opening_odds(open_odds_store)

        ready_picks, recheck_picks = build_3engine_picks(
            lead_mins, window_hrs, open_odds_store, tracker, live_players
        )
        used_players_run = set()
        avail_cash = min(wallet["scan_cap"], wallet["free_cash"])

        for pk in ready_picks:
            pls = {pk["Home Norm"], pk["Away Norm"]}
            if not pls.isdisjoint(used_players_run):
                continue
            stake = wallet["stakes"][pk["engine"]]
            if avail_cash < stake:
                continue

            title = f"{pk['strat_label']} | {pk['Outcome']} @ {pk['Bookie Odds']}x"
            db_legs = [{
                "Pick Key": pk["Pick Key"], "Match ID": pk["Match ID"], "Game ID": pk["Game ID"],
                "Start TS": pk["Start TS"], "Match Date": pk["Match Date"], "IST Time": pk["IST Time"],
                "League": pk["League"], "Match": pk["Match"], "Market": pk["Market"],
                "Outcome": pk["Outcome"], "Bookie Odds": pk["Bookie Odds"], "Fair Odds": pk["Fair Odds"],
                "EV %": pk["EV %"],
            }]
            ch = {"V14 %": pk["Avg Prob"], "V13 %": pk["Avg Prob"], "V12 %": pk["Avg Prob"], "V11.5 %": pk["Avg Prob"], "V10 %": pk["Avg Prob"]}
            sid, is_new = db_mod.save_slip(date_str, slot_str, title, db_legs, pk["Bookie Odds"], stake, ch)
            if not is_new:
                continue

            _log_clv_alert(pk["Match ID"], pk["U Key"], pk["Outcome"], pk["Bookie Odds"])
            avail_cash -= stake
            used_players_run.update(pls)
            code = _try_booking_code(base_url, pk)
            new_locked.append(pk)

            eng_badge = {"SAFE": "🛡️ SAFE (7%)", "MID": "⚡ MID (4%)", "VALUE": "🏆 VALUE (3.5%)"}[pk["engine"]]
            est_ret = round(stake * pk["Bookie Odds"], 0)
            msg = [
                f"🚨 <b>NEW BET #{sid}</b>  •  {eng_badge}",
                "━━━━━━━━━━━━━━━━━━━━",
                f"🏓 <b>{html.escape(pk['Match'])}</b>",
                f"🏆 <i>{html.escape(pk['League'])}</i>  •  ⏰ {html.escape(pk['IST Time'])}",
                "",
                f"🎯 <b>PICK:</b> <b>{html.escape(pk['Outcome'])}</b>  @  <code>{pk['Bookie Odds']}x</code>",
                f"💵 <b>BET AMOUNT:</b> <b>₹{stake:,.0f}</b>  <i>(Return: ₹{est_ret:,.0f})</i>",
            ]
            if code:
                msg.append(f"🎟️ <b>1xLite Code:</b> <code>{html.escape(code)}</code>")
            send_telegram("\n".join(msg))

        for pk in recheck_picks:
            recheck_sent += 1
            msg = [
                f"⏳ <b>WATCHLIST</b>  •  Re-check at {html.escape(pk['recheck_ist'])}",
                "━━━━━━━━━━━━━━━━━━━━",
                f"🏓 <b>{html.escape(pk['Match'])}</b>",
                f"🎯 {html.escape(pk['Outcome'])} @ <code>{pk['Bookie Odds']}x</code> <i>(Earlier match still live)</i>",
            ]
            send_telegram("\n".join(msg))

        sb_all, sb_today, by_eng, pend, settled = _scoreboards(date_str)
        wallet = _wallet_snapshot(start_bankroll, sb_all, pend)
        if not new_locked and recheck_sent == 0 and notify_empty:
            send_telegram(
                f"💤 <b>NO NEW BETS</b> <i>({slot_str})</i>\n"
                "━━━━━━━━━━━━━━━━━━━━\n"
                + _fmt_scoreboard_tg(wallet, sb_all, sb_today, by_eng)
                + _fmt_pending_tg(pend)
            )
    else:
        _save_opening_odds(open_odds_store)

    # 3. EXPORT JSON + MARKDOWN
    sb_all, sb_today, by_eng, pend, settled = _scoreboards(date_str)
    wallet = _wallet_snapshot(start_bankroll, sb_all, pend)
    _export_reports(date_str, slot_str, wallet, sb_all, sb_today, by_eng, pend, settled)
    print(f"[Done] Wrote {SUMMARY_MD_PATH} & {DASHBOARD_JSON_PATH}")


if __name__ == "__main__":
    main()
