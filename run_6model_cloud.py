"""
Headless Cloud Runner for 6-Model 3-Tier Consensus Table Tennis Engine
Models: V10 (5L), V18, V19, V21, V22, V23
Rules:
  - S1: V18 + V19 agree (>=87%, odds 1.15-1.40x, EV 2.5-15%)
  - S4: V10 + V22 agree (>=85%, odds 1.20-1.45x, EV 2.5-15%)
  - S5: V18 Alone       (>=90%, odds 1.15-1.40x, EV 2.5-15%)
  - S6: V21 + V23 agree (>=87%, odds 1.15-1.40x, EV 2.5-15%)

3-Tier Deduplicated Output (1 bet max per match, 8% Compounding):
  - TIER 1 (3/3 ALL WORKFLOWS): S4 or S6         [Audit: 29W-0L | 100% WR]
  - TIER 2 (2/3 ZERO-LOSS):     S5 (no S4/S6)    [Audit:  6W-0L | 100% WR]
  - TIER 3 (1/3 MAX PROFIT):    S1 only          [Audit: 14W-1L | 93.3% WR]
"""
from __future__ import annotations

import html
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd

import db_tt as db_mod
import engine_tt_v10 as eng10
import engine_tt_v18 as eng18
import engine_tt_v19 as eng19
import engine_tt_v21 as eng21
import engine_tt_v22 as eng22
import engine_tt_v23 as eng23
from features_tt_v18 import norm_league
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
# FRESH UNIFIED DATABASE FOR 6-MODEL 3-TIER ENGINE
# =====================================================================
DB_PATH = "tt_6model_predictions.db"
for _attr in ("DB_FILE", "DB_PATH", "DB_NAME", "DEFAULT_DB_PATH"):
    if hasattr(db_mod, _attr):
        setattr(db_mod, _attr, DB_PATH)

ENGINES = {
    "V10": (eng10, os.path.join("data", "v10_state.joblib"), "run_v10_engine"),
    "V18": (eng18, os.path.join("data", "v18_state.joblib"), "run_v18_engine"),
    "V19": (eng19, os.path.join("data", "v19_state.joblib"), "run_v19_engine"),
    "V21": (eng21, os.path.join("data", "v22_state.joblib"), "run_v21_engine"),
    "V22": (eng22, os.path.join("data", "v22_state.joblib"), "run_v22_engine"),
    "V23": (eng23, os.path.join("data", "v23_state.joblib"), "run_v23_engine"),
}
for _m_eng, _, _ in ENGINES.values():
    if hasattr(_m_eng, "DEFAULT_DB_PATH"):
        _m_eng.DEFAULT_DB_PATH = DB_PATH

RECENT_RESULTS_CSV = os.path.join("data", "cloud_recent_results.csv")
OPENING_ODDS_PATH = os.path.join("data", "opening_odds_6m.json")
SUMMARY_MD_PATH = "LATEST_PICKS.md"
DASHBOARD_JSON_PATH = os.path.join("docs", "dashboard_data.json")

COMMON_OUTCOMES = {
    "Home ML", "Away ML",
    "Home +1.5 Sets", "Away +1.5 Sets",
    "Home +2.5 Sets", "Away +2.5 Sets",
}

MIN_EV = 2.5
MAX_EV = 15.0

# Exact audited rule definitions: (models, min_prob, min_odd, max_odd)
RULES = {
    "S1": (["V18", "V19"], 87.0, 1.15, 1.40),
    "S4": (["V10", "V22"], 85.0, 1.20, 1.45),
    "S5": (["V18"],        90.0, 1.15, 1.40),
    "S6": (["V21", "V23"], 87.0, 1.15, 1.40),
}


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
# 0. OPENING ODDS & ANTI-DRIFT TRACKER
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


# =====================================================================
# 1. 6-MODEL STATE LOADER + INCREMENTAL LIVE RESULT REPLAY
# =====================================================================
def load_and_sync_all_states(base_url: str) -> list[dict]:
    loaded = {}
    min_base_ts = 10**18
    for tag, (eng, st_path, _) in ENGINES.items():
        if not os.path.exists(st_path):
            raise FileNotFoundError(f"Missing {st_path} for {tag}. Export it locally and commit to data/.")
        snap = joblib.load(st_path)
        st = snap["state"]
        mts = int(snap.get("max_ts") or 0)
        loaded[tag] = (eng, st, mts)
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
            if ts <= min_base_ts or hs == as_ or max(hs, as_) not in (3, 4):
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
        merged = merged[merged["Timestamp"] > min_base_ts].copy()
        merged["MatchID"] = pd.to_numeric(merged["MatchID"], errors="coerce").fillna(0).astype("int64")
        has_id = merged["MatchID"] > 0
        a = merged[has_id].drop_duplicates(subset=["MatchID"], keep="last")
        b = merged[~has_id].drop_duplicates(subset=["Timestamp", "HomeTeam", "AwayTeam", "HomeSets", "AwaySets"], keep="last")
        merged = pd.concat([a, b], ignore_index=True).sort_values(["Timestamp", "MatchID"], kind="mergesort").reset_index(drop=True)
        os.makedirs("data", exist_ok=True)
        merged.to_csv(RECENT_RESULTS_CSV, index=False)

    max_csv_ts = int(merged["Timestamp"].max()) if not merged.empty else 0
    replayed_log = []
    for tag, (eng, st, mts) in loaded.items():
        sub = merged[merged["Timestamp"] > mts] if not merged.empty else pd.DataFrame()
        if not sub.empty and hasattr(eng, "_feed_dataframe_to_state"):
            eng._feed_dataframe_to_state(st, sub)
        eng._CACHE["state"] = st
        eng._CACHE["max_csv_ts"] = max(max_csv_ts, mts)
        replayed_log.append(f"{tag}:{len(sub)}")

    print(f"[State] Loaded all 6 states | Replayed -> {', '.join(replayed_log)}")
    return fresh_rows


# =====================================================================
# 2. AUTO-GRADER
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
    if outcome_lbl == "Home +1.5 Sets": return "Won" if diff >= -1 else "Lost"
    if outcome_lbl == "Away +1.5 Sets": return "Won" if diff <= 1 else "Lost"
    if outcome_lbl == "Home +2.5 Sets": return "Won" if diff >= -2 else "Lost"
    if outcome_lbl == "Away +2.5 Sets": return "Won" if diff <= 2 else "Lost"
    return "Pending"


def _tier_of_slip(sl: dict) -> int:
    t = str(sl.get("slip_title") or "").upper()
    if "TIER 1" in t: return 1
    if "TIER 2" in t: return 2
    if "TIER 3" in t: return 3
    return 0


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
        if slip_res in ("Won", "Lost") and prev_res != slip_res and _tier_of_slip(sl) > 0:
            sl_copy = dict(sl)
            sl_copy.update({"legs": legs, "result": slip_res, "payout": payout, "net_profit": net})
            newly_settled.append(sl_copy)

    print(f"[Grader] Checked {len(fetched_days)} UTC days | Newly settled: {len(newly_settled)}")
    return newly_settled


# =====================================================================
# 3. HEADLESS SCAN + ODDS REFRESH
# =====================================================================
def _has_handicap_odds(bookie: dict) -> bool:
    return bool(bookie) and any(("+2.5" in k or "+1.5" in k) and float(v or 0.0) > 1.01 for k, v in bookie.items())


def run_headless_scan(base_url: str, lead_mins: int, window_hrs: float, max_gap: int, fresh_rows: list[dict], open_odds_store: dict) -> tuple[int, int, int]:
    bundle = eng18._load_bundle()
    live_games, line_games = fetch_1xlite_live_and_line_tt(base_url, headless=True)
    selected, f_stats = filter_immediate_next_window(
        live_games, line_games,
        window_hours=window_hrs, lead_minutes=lead_mins, max_gap=max_gap,
        existing_game_ids=db_mod.get_existing_game_ids(),
        existing_keys=db_mod.get_existing_match_keys(),
    )

    clean_sel = [
        g for g in selected
        if eng18.normalize_league_v18(g.get("league", ""), bundle["known_lg"]) not in eng18.BLACKLIST_LEAGUES
    ]

    scraped_ok, just_scraped_mids = 0, set()
    for g in clean_sel:
        h_prev = extract_player_last5_from_results(fresh_rows, g["home_team"], g["start_ts"], 5)
        a_prev = extract_player_last5_from_results(fresh_rows, g["away_team"], g["start_ts"], 5)
        if "masters" in str(g.get("league", "")).lower():
            g["best_of"] = 7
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
            if "masters" in str(m.get("league") or "").lower() or int(m.get("best_of") or 5) == 7:
                continue
            if eng18.normalize_league_v18(m.get("league", ""), bundle["known_lg"]) in eng18.BLACKLIST_LEAGUES:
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
                db_mod.update_bookie_odds(m["id"], fresh_odds)
                refreshed_ok += 1
        except Exception:
            pass

    print(f"[Scan] Window: {f_stats.get('window_str')} | New: {len(clean_sel)} (Odds: {scraped_ok}) | Refreshed: {refreshed_ok}")
    return len(clean_sel), scraped_ok, refreshed_ok


# =====================================================================
# 4. 6-MODEL 3-TIER CONSENSUS EVALUATOR (S1, S4, S5, S6)
# =====================================================================
def _extract_probs(oo: dict) -> dict[str, dict]:
    """Maps outcome label -> {u_key, market, prob_pct, fair_odds}."""
    out = {}
    for item in (oo.get("markets") or []):
        lbl = item.get("outcome")
        if lbl in COMMON_OUTCOMES:
            out[lbl] = {
                "u_key": item["u_key"],
                "market": item["market"],
                "prob_pct": float(item["prob_pct"]),
                "fair_odds": item.get("fair_odds", 0.0),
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


def build_3tier_picks(lead_mins: int, window_hrs: float, max_upward_drift: float, open_odds_store: dict, tier_mode: str) -> list[dict]:
    now_ist = datetime.now(IST)
    dates_check = [now_ist.strftime("%Y-%m-%d"), (now_ist + timedelta(days=1)).strftime("%Y-%m-%d")]
    now_ts = int(datetime.now(timezone.utc).timestamp())
    min_start_ts = now_ts + max(180, int(lead_mins) * 60)
    max_start_ts = now_ts + int(window_hrs * 3600)

    used_mids, used_gids, pending_players = _get_used_matches_and_pending_players()
    seen_mids, picks = set(), []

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
            if not bookie or int(m.get("best_of") or 5) == 7:
                continue

            gid_s = str(m.get("game_id") or "").strip()
            if mid in used_mids or (gid_s and gid_s in used_gids):
                continue

            h_norm, a_norm = norm_player(m["home_team"]), norm_player(m["away_team"])
            if h_norm in pending_players or a_norm in pending_players:
                continue

            # Run all 6 models on this match
            model_probs = {}
            is_blacklisted = False
            for tag, (eng, _, fn_name) in ENGINES.items():
                oo = getattr(eng, fn_name)(m)
                meta = oo.get("meta") or {}
                if int(meta.get("is_bo7", 0)) == 1 or meta.get("is_blacklisted"):
                    is_blacklisted = True
                    break
                model_probs[tag] = _extract_probs(oo)
            if is_blacklisted:
                continue

            # Evaluate all 4 rules (S1, S4, S5, S6) per outcome
            best_for_match = None
            for out_lbl in COMMON_OUTCOMES:
                # Find u_key and bookie odd from V22/V18
                ref_info = model_probs["V22"].get(out_lbl) or model_probs["V18"].get(out_lbl)
                if not ref_info:
                    continue
                u_key = ref_info["u_key"]
                b_odd = round(float(bookie.get(u_key, 0.0) or 0.0), 2)
                if b_odd < 1.15 or b_odd > 1.45:
                    continue
                drift = _get_odds_drift(open_odds_store, mid, u_key, b_odd)
                if drift >= max_upward_drift:
                    continue

                triggered_rules = []
                rule_probs = {}
                for r_name, (m_list, min_p, lo_o, hi_o) in RULES.items():
                    if not (lo_o <= b_odd <= hi_o):
                        continue
                    ok_all, ps = True, []
                    for mn in m_list:
                        info = model_probs[mn].get(out_lbl)
                        if not info:
                            ok_all = False
                            break
                        p_pct = info["prob_pct"]
                        ev = ((p_pct / 100.0) * b_odd - 1.0) * 100.0
                        if p_pct < min_p or not (MIN_EV <= ev <= MAX_EV):
                            ok_all = False
                            break
                        ps.append(p_pct)
                    if ok_all:
                        triggered_rules.append(r_name)
                        rule_probs[r_name] = float(np.mean(ps))

                if not triggered_rules:
                    continue

                # Determine Tier (1 = S4 or S6, 2 = S5 only, 3 = S1 only)
                if "S4" in triggered_rules or "S6" in triggered_rules:
                    tier = 1
                elif "S5" in triggered_rules:
                    tier = 2
                else:
                    tier = 3

                # Respect tier_mode filter
                if tier_mode == "tier1_only" and tier > 1:
                    continue
                if tier_mode == "zero_loss_only" and tier > 2:
                    continue

                avg_p = round(float(np.mean(list(rule_probs.values()))), 2)
                ev_pct = round(((avg_p / 100.0) * b_odd - 1.0) * 100.0, 2)
                cand = {
                    "tier": tier,
                    "rules": triggered_rules,
                    "Pick Key": f"M6T{tier}|{mid}|{u_key}",
                    "U Key": u_key, "Match ID": mid, "Game ID": gid_s,
                    "Start TS": st_ts, "Match Date": m["match_date"],
                    "IST Time": m["ist_time"], "League": m["league"],
                    "Match": f"{m['home_team']} vs {m['away_team']}",
                    "Home Norm": h_norm, "Away Norm": a_norm,
                    "Market": ref_info["market"], "Outcome": out_lbl,
                    "Bookie Odds": b_odd, "Fair Odds": ref_info["fair_odds"],
                    "Drift": drift, "Avg Prob": avg_p, "EV %": ev_pct,
                    "Model Probs": {
                        mn: round(model_probs[mn][out_lbl]["prob_pct"], 1)
                        for mn in ("V10", "V18", "V19", "V21", "V22", "V23")
                        if out_lbl in model_probs[mn]
                    },
                    "URL": m.get("odds_url", ""),
                }
                # Prefer higher tier (lower number), then higher avg_p
                if best_for_match is None or (-cand["tier"], cand["Avg Prob"]) > (-best_for_match["tier"], best_for_match["Avg Prob"]):
                    best_for_match = cand

            if best_for_match is not None:
                picks.append(best_for_match)

    picks.sort(key=lambda x: (x["tier"], -x["Avg Prob"], -x["EV %"]))
    print(f"[Pool] Found {len(picks)} deduplicated 6-Model picks (Tier mode={tier_mode})")
    return picks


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


def _scoreboards():
    all_slips = [s for s in (db_mod.get_slips(None) or []) if _tier_of_slip(s) > 0]
    t1 = [s for s in all_slips if _tier_of_slip(s) == 1]
    t2 = [s for s in all_slips if _tier_of_slip(s) == 2]
    t3 = [s for s in all_slips if _tier_of_slip(s) == 3]
    pend = sorted([s for s in all_slips if s.get("result") not in ("Won", "Lost")], key=lambda x: int(x.get("id") or 0), reverse=True)
    settled = sorted([s for s in all_slips if s.get("result") in ("Won", "Lost")], key=lambda x: int(x.get("id") or 0), reverse=True)
    return _calc_board(all_slips), _calc_board(t1), _calc_board(t2), _calc_board(t3), pend, settled


def _wallet_snapshot(start_bankroll: float, sb_all: dict, pending_slips: list[dict]) -> dict:
    equity = max(1000.0, round(start_bankroll + float(sb_all["net"]), 2))
    locked = round(sum(float(s.get("stake") or 0.0) for s in pending_slips), 2)
    free_cash = round(max(0.0, equity - locked), 2)
    return {
        "equity": equity, "locked": locked, "free_cash": free_cash,
        "stake_8pct": max(50.0, round(equity * 0.08, 0)),
        "scan_cap": round(equity * 0.32, 0),
    }


def _fmt_scoreboard_tg(wallet: dict, sb_all: dict, sb1: dict, sb2: dict, sb3: dict) -> str:
    lines = [
        "<b>📈 6-Model 3-Tier Scoreboard</b>",
        f"• <b>Bankroll:</b> ₹{wallet['equity']:,.0f} | <b>Free:</b> ₹{wallet['free_cash']:,.0f} | <b>Locked:</b> ₹{wallet['locked']:,.0f}",
        f"• <b>Record:</b> {sb_all['won']}W - {sb_all['lost']}L ({sb_all['wr']:.1f}% WR) | <b>Pending:</b> {sb_all['pending']}",
        f"• <b>Net Profit:</b> <b>₹{sb_all['net']:+,.0f}</b> | <b>ROI:</b> <b>{sb_all['roi']:+.2f}%</b>",
    ]
    if sb1["total"] > 0:
        lines.append(f"  ↳ 💎 TIER 1 (3/3 Lock): {sb1['won']}W-{sb1['lost']}L ({sb1['wr']:.1f}%) | ₹{sb1['net']:+,.0f}")
    if sb2["total"] > 0:
        lines.append(f"  ↳ 🛡️ TIER 2 (2/3 Zero-Loss): {sb2['won']}W-{sb2['lost']}L ({sb2['wr']:.1f}%) | ₹{sb2['net']:+,.0f}")
    if sb3["total"] > 0:
        lines.append(f"  ↳ 🔥 TIER 3 (1/3 Max Profit): {sb3['won']}W-{sb3['lost']}L ({sb3['wr']:.1f}%) | ₹{sb3['net']:+,.0f}")
    return "\n".join(lines)


def main():
    db_mod.init_db()
    run_mode = str(os.getenv("RUN_MODE", "scan_and_grade")).strip().lower()
    tier_mode = str(os.getenv("TIER_MODE", "all_3_tiers")).strip().lower()
    base_url = str(os.getenv("BASE_URL", "")).strip() or DEFAULT_BASE_URL
    lead_mins = _env_int("LEAD_MINS", 15)
    window_hrs = _env_float("WINDOW_HRS", 3.0)
    max_gap = _env_int("MAX_GAP", 1)
    max_upward_drift = _env_float("MAX_UPWARD_DRIFT", 0.05)
    start_bankroll = _env_float("START_BANKROLL", 10000.0)
    notify_empty = _env_bool("NOTIFY_IF_EMPTY", True)
    reverify_all = (run_mode == "reverify_and_grade") or _env_bool("REVERIFY_ALL", False)

    now_ist = datetime.now(IST)
    date_str = now_ist.strftime("%Y-%m-%d")
    slot_str = now_ist.strftime("%I:%M %p IST")

    open_odds_store = _load_opening_odds()
    fresh_rows = load_and_sync_all_states(base_url)

    # 1. AUTO-GRADE FIRST
    newly_settled = auto_grade_all(fresh_rows, base_url, reverify_all=reverify_all)
    sb_all, sb1, sb2, sb3, pend, settled = _scoreboards()
    wallet = _wallet_snapshot(start_bankroll, sb_all, pend)

    if newly_settled or run_mode in ("reverify_and_grade", "grade_only"):
        lines = [f"<b>📊 6-Model Settlement Update ({slot_str})</b>"]
        for sl in newly_settled:
            icon = "✅ WON" if sl["result"] == "Won" else "❌ LOST"
            lines.append(f"<b>{icon} | Slip #{sl['id']}</b> ({sl['combined_odds']}x | Net: <b>₹{sl['net_profit']:+,.0f}</b>)")
            for lg in (sl.get("legs") or []):
                lines.append(f"  • {html.escape(str(lg['Match']))}: <b>{html.escape(str(lg['Outcome']))}</b> → <code>{html.escape(str(lg.get('Actual Score', '-')))}</code>")
        lines.append("")
        lines.append(_fmt_scoreboard_tg(wallet, sb_all, sb1, sb2, sb3))
        send_telegram("\n".join(lines))

    # 2. SCAN & EVALUATE 6-MODEL 3-TIER PICKS
    new_locked = []
    if run_mode not in ("grade_only", "reverify_and_grade"):
        scanned_n, _, refreshed_n = run_headless_scan(base_url, lead_mins, window_hrs, max_gap, fresh_rows, open_odds_store)
        _save_opening_odds(open_odds_store)

        picks = build_3tier_picks(lead_mins, window_hrs, max_upward_drift, open_odds_store, tier_mode)
        used_players_run = set()
        avail_cash = min(wallet["scan_cap"], wallet["free_cash"])

        for pk in picks:
            pls = {pk["Home Norm"], pk["Away Norm"]}
            if not pls.isdisjoint(used_players_run):
                continue
            stake = wallet["stake_8pct"]
            if avail_cash < stake:
                break

            tier_meta = {
                1: ("💎 TIER 1 — ALL 3 (3/3 LOCK)", "Max Profit + Zero-Loss + Zero-Loss Multi"),
                2: ("🛡️ TIER 2 — ZERO-LOSS (2/3)", "Max Profit + Zero-Loss"),
                3: ("🔥 TIER 3 — MAX PROFIT (1/3)", "Max Profit Only"),
            }[pk["tier"]]

            rules_str = "+".join(pk["rules"])
            title = f"{tier_meta[0]} | {rules_str} | {pk['Outcome']} @ {pk['Bookie Odds']}x"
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

            avail_cash -= stake
            used_players_run.update(pls)
            code = _try_booking_code(base_url, pk)
            new_locked.append(pk)

            mp_txt = " | ".join(f"{k}:{v}%" for k, v in pk["Model Probs"].items())
            est_ret = round(stake * pk["Bookie Odds"], 0)
            msg = [
                f"<b>{tier_meta[0]} #{sid}</b>",
                f"<i>Appears In: {tier_meta[1]} | Rules: <b>{rules_str}</b></i>",
                f"<b>Odds:</b> <code>{pk['Bookie Odds']}x</code> | <b>Stake (8%):</b> <b>₹{stake:,.0f}</b> | <b>Return:</b> ₹{est_ret:,.0f} | <b>EV:</b> <b>{pk['EV %']:+.1f}%</b>",
                "",
                f"🏓 <b>{html.escape(pk['Match'])}</b> <i>[{html.escape(pk['League'])}]</i> ({html.escape(pk['IST Time'])})",
                f"↳ Pick: <b>{html.escape(pk['Outcome'])} @ {pk['Bookie Odds']}</b>",
                f"↳ Models: <code>{mp_txt}</code>",
            ]
            if code:
                msg.append(f"\n🎟️ <b>1xLite Code:</b> <code>{html.escape(code)}</code>")
            send_telegram("\n".join(msg))

        sb_all, sb1, sb2, sb3, pend, settled = _scoreboards()
        wallet = _wallet_snapshot(start_bankroll, sb_all, pend)
        if not new_locked and notify_empty:
            send_telegram(
                f"ℹ️ <b>6-Model Scan Done ({slot_str})</b>\n"
                f"New: {scanned_n} | Refreshed: {refreshed_n} | Picks: <b>0</b>\n\n"
                + _fmt_scoreboard_tg(wallet, sb_all, sb1, sb2, sb3)
            )
    else:
        _save_opening_odds(open_odds_store)

    # 3. EXPORT JSON + MARKDOWN
    sb_all, sb1, sb2, sb3, pend, settled = _scoreboards()
    wallet = _wallet_snapshot(start_bankroll, sb_all, pend)
    os.makedirs(os.path.dirname(DASHBOARD_JSON_PATH), exist_ok=True)
    with open(DASHBOARD_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "updated_at": f"{date_str} {slot_str}",
            "bankroll": wallet["equity"], "locked_stake": wallet["locked"], "free_cash": wallet["free_cash"],
            "scoreboard": {"all": sb_all, "tier1": sb1, "tier2": sb2, "tier3": sb3},
            "pending": pend, "history": settled,
        }, f, indent=2, default=str)

    md = [
        "# 🏓 6-Model 3-Tier Sniper Report",
        f"**Last Run:** `{date_str} {slot_str}` | **Bankroll:** `₹{wallet['equity']:,.0f}` | **Free:** `₹{wallet['free_cash']:,.0f}`",
        "",
        "| Tier | Total | Pending | Record (W-L) | Win Rate | Net Profit (₹) | ROI % |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **💎 TIER 1 (3/3 Lock)** | {sb1['total']} | {sb1['pending']} | {sb1['won']}W - {sb1['lost']}L | {sb1['wr']:.1f}% | ₹{sb1['net']:+,.0f} | {sb1['roi']:+.2f}% |",
        f"| **🛡️ TIER 2 (2/3 Zero-Loss)** | {sb2['total']} | {sb2['pending']} | {sb2['won']}W - {sb2['lost']}L | {sb2['wr']:.1f}% | ₹{sb2['net']:+,.0f} | {sb2['roi']:+.2f}% |",
        f"| **🔥 TIER 3 (1/3 Max Profit)** | {sb3['total']} | {sb3['pending']} | {sb3['won']}W - {sb3['lost']}L | {sb3['wr']:.1f}% | ₹{sb3['net']:+,.0f} | {sb3['roi']:+.2f}% |",
        f"| **🏆 Combined Total** | {sb_all['total']} | {sb_all['pending']} | {sb_all['won']}W - {sb_all['lost']}L | {sb_all['wr']:.1f}% | ₹{sb_all['net']:+,.0f} | {sb_all['roi']:+.2f}% |",
    ]
    with open(SUMMARY_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[Done] Wrote {SUMMARY_MD_PATH} & {DASHBOARD_JSON_PATH}")


if __name__ == "__main__":
    main()