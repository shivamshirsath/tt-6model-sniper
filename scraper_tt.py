import os
import re
import json
import math
import time
import unicodedata
import urllib.parse
import concurrent.futures
from datetime import datetime, timezone, timedelta
import pandas as pd
from curl_cffi import requests as cffi_requests

DEFAULT_BASE_URL = "https://1xlite-88560.pro/en/line/table-tennis"
IST = timezone(timedelta(hours=5, minutes=30))
DATA_CSV = os.path.join("data", "master_tt_data.csv")

_CSV_TAIL_CACHE = {"mtime": 0.0, "df": None}


def _safe_int(val, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return int(f)
    except (TypeError, ValueError):
        return default


def _strip_accents(text: str) -> str:
    if not text:
        return ""
    text = text.replace("ß", "ss").replace("ø", "o").replace("Ø", "O").replace("ł", "l").replace("Ł", "L")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def norm_player(name: str) -> str:
    s = _strip_accents(name or "").lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _slugify(text: str) -> str:
    s = _strip_accents(text or "").lower().strip()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-") or "match"


def _is_blocked_event(o1: str, o2: str, league: str) -> bool:
    txt = f"{o1} {o2} {league}".lower()
    bad_terms = (
        "ai table tennis", "cyber", "esports", "simulated", "srl",
        "3x3", "4x4", "doubles", "/",
    )
    return any(b in txt for b in bad_terms)


def _detect_best_of(league: str, mio: dict = None) -> int:
    info_txt = f"{league} {json.dumps(mio or {})}".lower()
    if "7 sets" in info_txt or "7 games" in info_txt or "masters" in info_txt:
        return 7
    return 5


def _get_json_cffi(session, url: str, params: dict = None, referer: str = DEFAULT_BASE_URL, retries: int = 3):
    headers = {
        "Referer": referer,
        "Accept": "application/json, text/plain, */*",
        "X-Requested-With": "XMLHttpRequest",
    }
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, headers=headers, timeout=14)
            if r.status_code == 200 and r.text.strip().startswith("{"):
                return r.json()
            if r.status_code in (429, 502, 503, 504):
                time.sleep(1.2 * (attempt + 1))
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return None


def _get_cached_csv_tail(n_rows: int = 25000):
    """Caches the tail of master_tt_data.csv in RAM, refreshing only when file mtime changes."""
    if not os.path.exists(DATA_CSV):
        return None
    try:
        mtime = os.path.getmtime(DATA_CSV)
        if _CSV_TAIL_CACHE["df"] is None or _CSV_TAIL_CACHE["mtime"] != mtime:
            df_tail = pd.read_csv(DATA_CSV, low_memory=False).tail(n_rows).copy()
            df_tail["_h_norm"] = df_tail["HomeTeam"].astype(str).map(norm_player)
            df_tail["_a_norm"] = df_tail["AwayTeam"].astype(str).map(norm_player)
            _CSV_TAIL_CACHE["mtime"] = mtime
            _CSV_TAIL_CACHE["df"] = df_tail
        return _CSV_TAIL_CACHE["df"]
    except Exception:
        return None


def fetch_1xlite_live_and_line_tt(base_url: str = DEFAULT_BASE_URL, headless: bool = False) -> tuple:
    """
    Fetches ALL live and scheduled Table Tennis (sports=10) matches from 1xLite.
    Bypasses the 50-match global cap by fetching LineFeed championship-by-championship.
    Returns (live_games, line_games).
    """
    parsed = urllib.parse.urlparse(base_url.strip())
    host = f"{parsed.scheme}://{parsed.netloc}"

    live_map, line_map = {}, {}

    def _parse_list(val_list: list, feed: str):
        target = live_map if feed == "live" else line_map
        for g in val_list:
            if not isinstance(g, dict):
                continue
            si = g.get("SI")
            if si is not None and _safe_int(si, -1) != 10:
                continue
            gid = str(g.get("I") or g.get("CI") or "").strip()
            o1 = str(g.get("O1") or g.get("O1E") or "").strip()
            o2 = str(g.get("O2") or g.get("O2E") or "").strip()
            league = str(g.get("L") or g.get("LE") or "Table Tennis").strip()
            champ_id = g.get("LI") or 0
            start_ts = _safe_int(g.get("S"), 0)
            if not gid or not o1 or not o2 or not start_ts:
                continue
            if _is_blocked_event(o1, o2, league):
                continue

            dt_ist = datetime.fromtimestamp(start_ts, tz=timezone.utc).astimezone(IST)
            champ_slug = f"{champ_id}-{_slugify(league)}" if champ_id else _slugify(league)
            match_slug = f"{gid}-{_slugify(o1)}-{_slugify(o2)}"
            url = f"{host}/en/{feed}/table-tennis/{champ_slug}/{match_slug}"

            sc_obj = g.get("SC") or {}
            fs_obj = sc_obj.get("FS") or {}
            live_hs = _safe_int(fs_obj.get("S1"), 0)
            live_as = _safe_int(fs_obj.get("S2"), 0)

            target[gid] = {
                "game_id": gid,
                "start_ts": start_ts,
                "ist_time": dt_ist.strftime("%H:%M IST"),
                "match_date": dt_ist.strftime("%Y-%m-%d"),
                "league": league,
                "best_of": _detect_best_of(league, g.get("MIO")),
                "home_team": o1,
                "away_team": o2,
                "home_norm": norm_player(o1),
                "away_norm": norm_player(o2),
                "feed": feed,
                "url": url,
                "live_hs": live_hs,
                "live_as": live_as,
            }

    champ_ids = []
    working_prefix = "/service-api"

    with cffi_requests.Session(impersonate="chrome") as s:
        # 1. Fetch LiveFeed
        for path in (
            "/service-api/LiveFeed/Get1x2_VZip?sports=10&count=1000&lng=en&mode=4&getEmpty=true",
            "/LiveFeed/Get1x2_VZip?sports=10&count=1000&lng=en&mode=4&getEmpty=true",
        ):
            if live_map:
                break
            data = _get_json_cffi(s, f"{host}{path}", referer=base_url, retries=2)
            if data and isinstance(data.get("Value"), list) and data["Value"]:
                _parse_list(data["Value"], "live")

        # 2. Fetch ALL active Table Tennis Championships
        for prefix in ("/service-api", ""):
            c_url = f"{host}{prefix}/LineFeed/GetChampsZip?sport=10&lng=en"
            c_data = _get_json_cffi(s, c_url, referer=base_url, retries=2)
            if c_data and isinstance(c_data.get("Value"), list) and c_data["Value"]:
                working_prefix = prefix
                for c in c_data["Value"]:
                    cid = c.get("LI")
                    cname = str(c.get("L") or c.get("LE") or "")
                    if cid and not _is_blocked_event("", "", cname):
                        champ_ids.append(_safe_int(cid, 0))
                champ_ids = [cid for cid in champ_ids if cid > 0]
                break

        # 3. Fetch scheduled matches per championship in parallel
        if champ_ids:
            def _fetch_champ(cid: int):
                with cffi_requests.Session(impersonate="chrome") as sess:
                    u = f"{host}{working_prefix}/LineFeed/Get1x2_VZip?sports=10&champs={cid}&count=500&lng=en&mode=4&getEmpty=true"
                    d = _get_json_cffi(sess, u, referer=base_url, retries=2)
                    return d.get("Value") if (d and isinstance(d.get("Value"), list)) else []

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                for val_list in ex.map(_fetch_champ, champ_ids):
                    if val_list:
                        _parse_list(val_list, "line")

        # 4. Safety net fallback
        if not line_map:
            for path in (
                "/service-api/LineFeed/Get1x2_VZip?sports=10&count=5000&lng=en&mode=4&getEmpty=true",
                "/LineFeed/Get1x2_VZip?sports=10&count=5000&lng=en&mode=4&getEmpty=true",
            ):
                data = _get_json_cffi(s, f"{host}{path}", referer=base_url, retries=2)
                if data and isinstance(data.get("Value"), list) and data["Value"]:
                    _parse_list(data["Value"], "line")
                    break

    return list(live_map.values()), list(line_map.values())


def filter_immediate_next_window(
    live_games: list,
    line_games: list,
    window_hours: float = 4.5,
    lead_minutes: int = 15,
    max_gap: int = 1,
    existing_game_ids: set = None,
    existing_keys: set = None,
) -> tuple:
    """
    Filters upcoming matches to [now + lead_minutes, now + lead_minutes + window_hours].
    max_gap=0 -> Strict Immediate Next Match Only (0 prior matches, not live).
    max_gap=1 -> Allows up to 1 prior/live match in between (unlocks 150+ matches).
    """
    existing_game_ids = existing_game_ids or set()
    existing_keys = existing_keys or set()
    now_ts = int(datetime.now(timezone.utc).timestamp())
    min_ts = now_ts + int(lead_minutes * 60)
    max_ts = min_ts + int(window_hours * 3600)

    live_players = set()
    for lg in live_games:
        live_players.add(lg["home_norm"])
        live_players.add(lg["away_norm"])

    all_sched = [g for g in line_games if g["start_ts"] >= (now_ts - 120)]
    sched_by_player = {}
    for g in all_sched:
        t = g["start_ts"]
        for p in (g["home_norm"], g["away_norm"]):
            sched_by_player.setdefault(p, []).append(t)

    in_window = [g for g in all_sched if min_ts <= g["start_ts"] <= max_ts]
    in_window.sort(key=lambda x: x["start_ts"])

    selected = []
    skipped_gap = 0
    skipped_db = 0

    for g in in_window:
        hp, ap = g["home_norm"], g["away_norm"]
        t = g["start_ts"]

        h_prior = (1 if hp in live_players else 0) + sum(1 for ts in sched_by_player.get(hp, []) if ts < t)
        a_prior = (1 if ap in live_players else 0) + sum(1 for ts in sched_by_player.get(ap, []) if ts < t)
        gap_cnt = max(h_prior, a_prior)

        if gap_cnt > max_gap:
            skipped_gap += 1
            continue

        m_key = (g["match_date"], re.sub(r"[^a-z0-9]", "", hp), re.sub(r"[^a-z0-9]", "", ap))
        if str(g["game_id"]) in existing_game_ids or m_key in existing_keys:
            skipped_db += 1
            continue

        g["gap_count"] = gap_cnt
        g["gap_tag"] = "🟢 0-Gap" if gap_cnt == 0 else "🟡 1-Gap"
        selected.append(g)

    min_ist = datetime.fromtimestamp(min_ts, tz=timezone.utc).astimezone(IST).strftime("%H:%M IST")
    max_ist = datetime.fromtimestamp(max_ts, tz=timezone.utc).astimezone(IST).strftime("%H:%M IST")

    stats = {
        "window_str": f"{min_ist} → {max_ist}",
        "total_line": len(line_games),
        "live_now": len(live_games),
        "in_window": len(in_window),
        "skipped_gap": skipped_gap,
        "skipped_db": skipped_db,
        "ready_new": len(selected),
    }
    return selected, stats


def _parse_result_score(score_str: str, match_infos: dict):
    if not score_str:
        return None
    main_part = score_str.split("(")[0].strip()
    sep = ":" if ":" in main_part else ("-" if "-" in main_part else None)
    if not sep:
        return None
    parts = main_part.split(sep)
    if len(parts) != 2:
        return None
    try:
        hs, as_ = int(parts[0].strip()), int(parts[1].strip())
    except ValueError:
        return None

    info_txt = str((match_infos or {}).get("3") or "").lower()
    if "7" in info_txt or max(hs, as_) == 4:
        bo, win_req = 7, 4
    elif "5" in info_txt or max(hs, as_) == 3:
        bo, win_req = 5, 3
    else:
        return None

    if max(hs, as_) != win_req or hs == as_:
        return None

    total_pts = 0
    if "(" in score_str and ")" in score_str:
        inner = score_str.split("(", 1)[1].split(")", 1)[0]
        for g in inner.split(","):
            g = g.strip()
            g_sep = ":" if ":" in g else ("-" if "-" in g else None)
            if g_sep:
                gp = g.split(g_sep)
                if len(gp) == 2 and gp[0].strip().isdigit() and gp[1].strip().isdigit():
                    total_pts += int(gp[0].strip()) + int(gp[1].strip())

    return hs, as_, bo, total_pts


def fetch_1xlite_results_for_utc_day(d_str: str, base_url: str = DEFAULT_BASE_URL) -> list:
    parsed_u = urllib.parse.urlparse(base_url.strip())
    host = f"{parsed_u.scheme}://{parsed_u.netloc}"
    api_base = f"{host}/service-api/result/web/api"
    ref = f"{host}/en/results"

    dt_obj = datetime.strptime(d_str[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    d_from = int(dt_obj.timestamp())
    d_to = d_from + 86400

    rows = []
    with cffi_requests.Session(impersonate="chrome") as s:
        c_data = _get_json_cffi(
            s,
            f"{api_base}/v2/champs",
            {"dateFrom": d_from, "dateTo": d_to, "lng": "en", "ref": 71, "sportIds": 10},
            referer=ref,
        )
        if not c_data:
            return []

        real_champs = [
            c for c in (c_data.get("items") or [])
            if c.get("id") and not _is_blocked_event("", "", str(c.get("name") or ""))
        ]

        for c in real_champs:
            cid = c["id"]
            cname = str(c.get("name") or "Table Tennis").strip()
            g_data = _get_json_cffi(
                s,
                f"{api_base}/v3/games",
                {"champId": cid, "dateFrom": d_from, "dateTo": d_to, "lng": "en", "ref": 71},
                referer=ref,
            )
            time.sleep(0.05)
            if not g_data:
                continue

            for g in g_data.get("items") or []:
                h_name = str(g.get("opp1") or "").strip()
                a_name = str(g.get("opp2") or "").strip()
                ts = _safe_int(g.get("dateStart"), 0)
                if not h_name or not a_name or not ts or _is_blocked_event(h_name, a_name, cname):
                    continue

                parsed = _parse_result_score(str(g.get("score") or ""), g.get("matchInfos") or {})
                if not parsed:
                    continue
                hs, as_, bo, tot_pts = parsed

                rows.append({
                    "MatchID": _safe_int(g.get("id"), 0),
                    "Timestamp": ts,
                    "Date": datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    "League": str(g.get("champName") or cname).strip(),
                    "BestOf": bo,
                    "HomeTeam": h_name,
                    "AwayTeam": a_name,
                    "HomeSets": hs,
                    "AwaySets": as_,
                    "TotalPts": tot_pts,
                })

    return rows


def sync_recent_1xlite_results(days_back: int = 3, base_url: str = DEFAULT_BASE_URL) -> list:
    now_utc = datetime.now(timezone.utc)
    utc_days = [(now_utc - timedelta(days=k)).strftime("%Y-%m-%d") for k in range(days_back + 1)]

    recent_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for res in ex.map(lambda d: fetch_1xlite_results_for_utc_day(d, base_url), utc_days):
            if res:
                recent_rows.extend(res)

    if recent_rows and os.path.exists(DATA_CSV):
        try:
            df_old = pd.read_csv(DATA_CSV, low_memory=False)
            df_new = pd.DataFrame(recent_rows)
            df_comb = pd.concat([df_old, df_new], ignore_index=True)

            df_comb["MatchID"] = pd.to_numeric(df_comb["MatchID"], errors="coerce")
            has_id = df_comb["MatchID"].notna() & (df_comb["MatchID"] > 0)
            df_with_id = df_comb[has_id].drop_duplicates(subset=["MatchID"], keep="last")
            df_no_id = df_comb[~has_id].drop_duplicates(subset=["Timestamp", "HomeTeam", "AwayTeam"], keep="last")

            df_comb = pd.concat([df_with_id, df_no_id], ignore_index=True)
            df_comb = df_comb.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)

            tmp_path = DATA_CSV + ".tmp"
            df_comb.to_csv(tmp_path, index=False)
            os.replace(tmp_path, DATA_CSV)

            _CSV_TAIL_CACHE["df"] = None
            _CSV_TAIL_CACHE["mtime"] = 0.0
        except Exception as e:
            print(f"[sync_recent_1xlite_results] CSV merge failed: {e}")

    return recent_rows


def extract_player_last5_from_results(recent_rows: list, player_name: str, before_ts: int, max_prev: int = 5) -> list:
    p_norm = norm_player(player_name)
    hist = []
    seen = set()

    pool = list(recent_rows)
    df_tail = _get_cached_csv_tail(25000)
    if df_tail is not None:
        mask = (df_tail["_h_norm"] == p_norm) | (df_tail["_a_norm"] == p_norm)
        pool.extend(df_tail.loc[mask].to_dict("records"))

    for r in pool:
        mid = _safe_int(r.get("MatchID"), 0)
        ts = _safe_int(r.get("Timestamp"), 0)
        if not ts or ts >= before_ts or (mid and mid in seen):
            continue
        if mid:
            seen.add(mid)

        hn = norm_player(str(r.get("HomeTeam") or ""))
        an = norm_player(str(r.get("AwayTeam") or ""))
        if p_norm not in (hn, an):
            continue

        hs = _safe_int(r.get("HomeSets"), -1)
        as_ = _safe_int(r.get("AwaySets"), -1)
        if hs < 0 or as_ < 0 or hs == as_:
            continue

        is_home = (p_norm == hn)
        dt_ist = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(IST).strftime("%Y-%m-%d %H:%M")

        hist.append({
            "match_id": mid,
            "ts": ts,
            "date": dt_ist,
            "league": str(r.get("League") or ""),
            "opponent": str(r["AwayTeam"] if is_home else r["HomeTeam"]),
            "is_home": is_home,
            "team_sets": hs if is_home else as_,
            "opp_sets": as_ if is_home else hs,
            "total_pts": _safe_int(r.get("TotalPts"), 0),
        })

    hist.sort(key=lambda x: x["ts"], reverse=True)
    return hist[:max_prev]