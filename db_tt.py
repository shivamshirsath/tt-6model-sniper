import os
import re
import json
import sqlite3
from datetime import datetime, timezone, timedelta

DB_PATH = "tt_predictions.db"
IST = timezone(timedelta(hours=5, minutes=30))


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS matches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id TEXT UNIQUE,
            start_ts INTEGER,
            ist_time TEXT,
            match_date TEXT,
            league TEXT,
            best_of INTEGER DEFAULT 5,
            home_team TEXT,
            away_team TEXT,
            home_prev_matches TEXT,
            away_prev_matches TEXT,
            intraday_meta TEXT,
            odds_url TEXT,
            bookie_odds TEXT,
            odds_output TEXT,
            actual_score TEXT DEFAULT '',
            status TEXT DEFAULT 'Pending',
            created_at TEXT
        )
        """
    )
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS slips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            match_date TEXT,
            scan_slot TEXT,
            slip_title TEXT,
            legs_json TEXT,
            combined_odds REAL,
            stake REAL,
            v14_prob REAL,
            v13_prob REAL,
            v12_prob REAL,
            v11_prob REAL,
            v10_prob REAL,
            result TEXT DEFAULT 'Pending',
            payout REAL DEFAULT 0.0,
            net_profit REAL DEFAULT 0.0
        )
        """
    )
    conn.commit()
    conn.close()


def get_existing_game_ids() -> set:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT game_id FROM matches WHERE game_id IS NOT NULL AND game_id != ''")
    out = {str(r[0]) for r in c.fetchall()}
    conn.close()
    return out


def get_existing_match_keys(match_date: str = None) -> set:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    if match_date:
        c.execute("SELECT match_date, home_team, away_team FROM matches WHERE match_date = ?", (match_date,))
    else:
        c.execute("SELECT match_date, home_team, away_team FROM matches")
    out = {(r[0], _norm(r[1]), _norm(r[2])) for r in c.fetchall()}
    conn.close()
    return out


def save_match(
    game_id: str,
    start_ts: int,
    ist_time: str,
    match_date: str,
    league: str,
    best_of: int,
    home_team: str,
    away_team: str,
    home_prev: list,
    away_prev: list,
    odds_url: str = "",
) -> int:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    now_str = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        """
        INSERT OR IGNORE INTO matches
        (game_id, start_ts, ist_time, match_date, league, best_of, home_team, away_team,
         home_prev_matches, away_prev_matches, intraday_meta, odds_url, bookie_odds, odds_output, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '{}', ?, '{}', '{}', ?)
        """,
        (
            str(game_id),
            int(start_ts),
            ist_time,
            match_date,
            league,
            int(best_of),
            home_team,
            away_team,
            json.dumps(home_prev),
            json.dumps(away_prev),
            odds_url,
            now_str,
        ),
    )
    conn.commit()
    c.execute("SELECT id FROM matches WHERE game_id = ?", (str(game_id),))
    row = c.fetchone()
    conn.close()
    return int(row[0]) if row else 0


def update_odds_url(match_id: int, url: str):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE matches SET odds_url = ? WHERE id = ?", (url, int(match_id)))
    conn.commit()
    conn.close()


def clear_odds_url(match_id: int):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE matches SET odds_url = '', bookie_odds = '{}' WHERE id = ?", (int(match_id),))
    conn.commit()
    conn.close()


def update_bookie_odds(match_id: int, odds_dict: dict):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE matches SET bookie_odds = ? WHERE id = ?", (json.dumps(odds_dict), int(match_id)))
    conn.commit()
    conn.close()


def update_match_prediction(match_id: int, output_dict: dict):
    meta_json = json.dumps(output_dict.get("meta") or {})
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE matches SET odds_output = ?, intraday_meta = ? WHERE id = ?",
        (json.dumps(output_dict), meta_json, int(match_id)),
    )
    conn.commit()
    conn.close()


def update_match_result(match_id: int, actual_score: str, status: str = "Finished"):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE matches SET actual_score = ?, status = ? WHERE id = ?",
        (actual_score, status, int(match_id)),
    )
    conn.commit()
    conn.close()


def delete_match(match_id: int):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM matches WHERE id = ?", (int(match_id),))
    conn.commit()
    conn.close()


def get_all_matches() -> list:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        SELECT id, game_id, home_team, away_team, match_date, ist_time, league, status, actual_score
        FROM matches ORDER BY start_ts DESC, id DESC
        """
    )
    rows = c.fetchall()
    conn.close()
    return rows


def get_matches_by_date(match_date: str) -> list:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        SELECT id, game_id, home_team, away_team, match_date, ist_time, league, status, actual_score
        FROM matches WHERE match_date = ? ORDER BY start_ts ASC, id ASC
        """,
        (match_date,),
    )
    rows = c.fetchall()
    conn.close()
    return rows


def get_match_by_id(match_id: int) -> dict:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM matches WHERE id = ?", (int(match_id),))
    row = c.fetchone()
    conn.close()
    if not row:
        return None
    return {
        "id": row[0],
        "game_id": row[1],
        "start_ts": row[2],
        "ist_time": row[3],
        "match_date": row[4],
        "league": row[5],
        "best_of": row[6],
        "home_team": row[7],
        "away_team": row[8],
        "home_prev_matches": json.loads(row[9] or "[]"),
        "away_prev_matches": json.loads(row[10] or "[]"),
        "intraday_meta": json.loads(row[11] or "{}"),
        "odds_url": row[12] or "",
        "bookie_odds": json.loads(row[13] or "{}"),
        "odds_output": json.loads(row[14] or "{}"),
        "actual_score": row[15] or "",
        "status": row[16] or "Pending",
        "created_at": row[17] or "",
    }


def _slip_sig(legs: list) -> str:
    """Unique deterministic signature for a slip based on its legs (order-independent)."""
    parts = sorted(
        f"{str(lg.get('Game ID') or _norm(lg.get('Match', '')))}|{str(lg.get('Outcome', '')).strip().lower()}"
        for lg in (legs or [])
    )
    return "||".join(parts)


def find_duplicate_slip(legs: list) -> int:
    """Returns existing Slip ID if an identical slip is already in DB, else 0."""
    target_sig = _slip_sig(legs)
    if not target_sig:
        return 0
    for sl in get_slips():
        if _slip_sig(sl["legs"]) == target_sig:
            return int(sl["id"])
    return 0


def remove_duplicate_slips() -> int:
    """Deletes any duplicate slips already in DB (keeps the oldest one). Returns count removed."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, legs_json FROM slips ORDER BY id ASC")
    rows = c.fetchall()
    seen = set()
    to_delete = []
    for sid, ljson in rows:
        sig = _slip_sig(json.loads(ljson or "[]"))
        if sig in seen:
            to_delete.append((sid,))
        else:
            seen.add(sig)
    if to_delete:
        c.executemany("DELETE FROM slips WHERE id = ?", to_delete)
        conn.commit()
    conn.close()
    return len(to_delete)


def save_slip(
    match_date: str,
    scan_slot: str,
    slip_title: str,
    legs: list,
    combined_odds: float,
    stake: float,
    chances: dict,
) -> tuple:
    """Saves slip only if not already in DB. Returns (slip_id, is_new)."""
    existing_id = find_duplicate_slip(legs)
    if existing_id:
        return existing_id, False

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    now_str = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        """
        INSERT INTO slips
        (created_at, match_date, scan_slot, slip_title, legs_json, combined_odds, stake,
         v14_prob, v13_prob, v12_prob, v11_prob, v10_prob, result, payout, net_profit)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending', 0.0, 0.0)
        """,
        (
            now_str,
            match_date,
            scan_slot,
            slip_title,
            json.dumps(legs),
            float(combined_odds),
            float(stake),
            float(chances.get("V14 %", 0.0)),
            float(chances.get("V13 %", 0.0)),
            float(chances.get("V12 %", 0.0)),
            float(chances.get("V11.5 %", 0.0)),
            float(chances.get("V10 %", 0.0)),
        ),
    )
    slip_id = c.lastrowid
    conn.commit()
    conn.close()
    return int(slip_id), True


def get_slips(match_date: str = None) -> list:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    if match_date:
        c.execute("SELECT * FROM slips WHERE match_date = ? ORDER BY id DESC", (match_date,))
    else:
        c.execute("SELECT * FROM slips ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    out = []
    for r in rows:
        out.append({
            "id": r[0],
            "created_at": r[1],
            "match_date": r[2],
            "scan_slot": r[3],
            "slip_title": r[4],
            "legs": json.loads(r[5] or "[]"),
            "combined_odds": r[6],
            "stake": r[7],
            "v14_prob": r[8],
            "v13_prob": r[9],
            "v12_prob": r[10],
            "v11_prob": r[11],
            "v10_prob": r[12],
            "result": r[13],
            "payout": r[14],
            "net_profit": r[15],
        })
    return out


def update_slip_grade(slip_id: int, legs: list, result: str, payout: float, net_profit: float):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE slips SET legs_json = ?, result = ?, payout = ?, net_profit = ? WHERE id = ?",
        (json.dumps(legs), result, float(payout), float(net_profit), int(slip_id)),
    )
    conn.commit()
    conn.close()


def delete_slip(slip_id: int):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM slips WHERE id = ?", (int(slip_id),))
    conn.commit()
    conn.close()