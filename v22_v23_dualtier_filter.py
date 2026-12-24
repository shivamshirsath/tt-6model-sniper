"""
V22 + V23 Dual-Tier Sniper Filter, Telegram Formatter & CLV Tracker
Locked Rules:
  - Odds: 2.00x - 2.30x (Tier 1: ₹200) | 2.31x - 2.60x (Tier 2: ₹100)
  - Consensus: Each EV >= 4.0% | Avg EV 6.0% - 16.0% | Std <= 2.5%
  - Live Guard: MAX_UPWARD_DRIFT = 0.00 | Daily Stop-Loss = -₹450
  - Anti-Traps: Symmetric Freshness, Rest >= 45m, Cut BP 0-3 Sweep,
                Cut BP Last-2 W-L, Cut Opp 0W-2L Today, Cut H2H Lost Last 2
"""
from __future__ import annotations

import html
import sqlite3
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import numpy as np

IST = timezone(timedelta(hours=5, minutes=30))

# --- LOCKED PARAMETERS ---
LO_ODD, TIER1_MAX_ODD, HI_ODD = 2.00, 2.30, 2.60
MIN_EACH_EV = 4.0
MIN_AVG_EV, MAX_AVG_EV = 6.0, 16.0
MAX_STD_PCT = 2.5
MAX_UPWARD_DRIFT = 0.00
MIN_REST_MINS = 45.0

TIER1_STAKE = 200.0
TIER2_STAKE = 100.0
DAILY_STOP_LOSS = -450.0

BANNED_LEAGUES = {
    "setka cup. moldova",
    "setka cup. women",
    "masters. belarus",
    "masters. russia",
    "tt-cup. czech republic",
}
ALLOWED_OUTCOMES = ("Home ML", "Away ML", "Home +1.5 Sets", "Away +1.5 Sets")


def norm_player(name: str) -> str:
    return " ".join(str(name or "").strip().lower().split())


class IntradayStateTracker:
    """Builds exact pre-match intraday, form, H2H, and rest state from finished rows."""

    def __init__(self, finished_matches: list[dict]):
        self.day_hist = defaultdict(list)
        self.all_hist = defaultdict(lambda: deque(maxlen=5))
        self.h2h_hist = defaultdict(lambda: deque(maxlen=5))
        self.last_score: dict[str, tuple[int, int]] = {}
        self.last_ts: dict[str, int] = {}

        ordered = sorted(finished_matches, key=lambda x: int(x.get("start_ts") or 0))
        for m in ordered:
            ts = int(m.get("start_ts") or 0)
            day = datetime.fromtimestamp(ts, tz=IST).strftime("%Y-%m-%d")
            h, a = norm_player(m["home_team"]), norm_player(m["away_team"])
            hs, as_ = int(m["home_sets"]), int(m["away_sets"])
            pair = (min(h, a), max(h, a))

            if hs > as_:
                self.day_hist[(h, day)].append("W")
                self.all_hist[h].append("W")
                self.day_hist[(a, day)].append("L")
                self.all_hist[a].append("L")
                self.h2h_hist[pair].append(h)
            else:
                self.day_hist[(a, day)].append("W")
                self.all_hist[a].append("W")
                self.day_hist[(h, day)].append("L")
                self.all_hist[h].append("L")
                self.h2h_hist[pair].append(a)

            self.last_score[h] = (hs, as_)
            self.last_score[a] = (as_, hs)
            self.last_ts[h] = ts
            self.last_ts[a] = ts

    def evaluate_pick(
        self,
        match: dict,
        probs_v22: dict[str, float],
        probs_v23: dict[str, float],
        odds_map: dict[str, float],
        prev_odds_map: dict[str, float] | None = None,
        has_live_overlap: bool = False,
        today_pnl: float = 0.0,
    ) -> dict | None:
        """
        Returns:
          - None if rejected
          - dict with status='BET' (ready to bet) or status='RECHECK' (wait for earlier match)
        """
        if today_pnl <= DAILY_STOP_LOSS:
            return None

        lg = str(match.get("league") or "").strip().lower()
        if lg in BANNED_LEAGUES:
            return None

        ts = int(match.get("start_ts") or 0)
        day = datetime.fromtimestamp(ts, tz=IST).strftime("%Y-%m-%d")
        h, a = norm_player(match["home_team"]), norm_player(match["away_team"])

        h_day = "".join(self.day_hist[(h, day)])
        a_day = "".join(self.day_hist[(a, day)])
        # Symmetric Freshness: both 0 prior OR both 1+ prior
        if (len(h_day) == 0) != (len(a_day) == 0):
            return None

        h_all, a_all = "".join(self.all_hist[h]), "".join(self.all_hist[a])
        h_ls, a_ls = self.last_score.get(h, (0, 0)), self.last_score.get(a, (0, 0))
        h_rest = (ts - self.last_ts[h]) / 60.0 if h in self.last_ts else 999.0
        a_rest = (ts - self.last_ts[a]) / 60.0 if a in self.last_ts else 999.0
        pair = (min(h, a), max(h, a))
        h2h_list = list(self.h2h_hist[pair])

        best = None
        for out_lbl in ALLOWED_OUTCOMES:
            odd = float(odds_map.get(out_lbl) or 0.0)
            if not (LO_ODD <= odd <= HI_ODD):
                continue

            # Live Odds Guard: block rising odds (MAX_UPWARD_DRIFT = 0.00)
            if prev_odds_map and out_lbl in prev_odds_map:
                prev_o = float(prev_odds_map[out_lbl] or 0.0)
                if prev_o > 1.01 and (odd - prev_o) > MAX_UPWARD_DRIFT:
                    continue

            p22 = float(probs_v22.get(out_lbl) or 0.0)
            p23 = float(probs_v23.get(out_lbl) or 0.0)
            if p22 > 1.0:
                p22 /= 100.0
            if p23 > 1.0:
                p23 /= 100.0
            if p22 <= 0.01 or p23 <= 0.01:
                continue

            min_ev = (min(p22, p23) * odd - 1.0) * 100.0
            avg_p = (p22 + p23) / 2.0
            avg_ev = (avg_p * odd - 1.0) * 100.0
            std_p = float(np.std([p22, p23])) * 100.0

            if not (min_ev >= MIN_EACH_EV and MIN_AVG_EV <= avg_ev <= MAX_AVG_EV and std_p <= MAX_STD_PCT):
                continue

            is_h = out_lbl.startswith("Home")
            bp, opp = (h, a) if is_h else (a, h)
            bp_all = h_all if is_h else a_all
            opp_day = a_day if is_h else h_day
            bp_ls, opp_ls = (h_ls, a_ls) if is_h else (a_ls, h_ls)
            bp_rest = h_rest if is_h else a_rest
            h2h_lost2 = len(h2h_list) >= 2 and all(w == opp for w in h2h_list[-2:])

            # Hard Anti-Trap Filters
            if opp_day == "LL" or bp_all.endswith("WL") or bp_ls == (0, 3) or bp_rest < MIN_REST_MINS or h2h_lost2:
                continue

            if best is None or avg_ev > best["avg_ev"]:
                tier = 1 if odd <= TIER1_MAX_ODD else 2
                badges = []
                if avg_p >= 0.50:
                    badges.append("💎 AvgP >= 50%")
                if sum(opp_ls) == 5:
                    badges.append("⚡ Opp 5-Set War")
                if len(h_day) == 0 and len(a_day) == 0:
                    badges.append("🧊 0v0 Fresh")

                recheck_dt = datetime.fromtimestamp(max(ts - 600, 0), tz=IST).strftime("%H:%M IST")
                best = {
                    "status": "RECHECK" if has_live_overlap else "BET",
                    "recheck_ist": recheck_dt,
                    "tier": tier,
                    "stake": TIER1_STAKE if tier == 1 else TIER2_STAKE,
                    "outcome": out_lbl,
                    "odd": odd,
                    "avg_p": round(avg_p * 100.0, 1),
                    "p22": round(p22 * 100.0, 1),
                    "p23": round(p23 * 100.0, 1),
                    "avg_ev": round(avg_ev, 1),
                    "min_ev": round(min_ev, 1),
                    "std_p": round(std_p, 2),
                    "badges": badges,
                    "home": match["home_team"],
                    "away": match["away_team"],
                    "league": match.get("league", ""),
                    "start_ts": ts,
                }
        return best


def format_telegram_html(pick: dict) -> str:
    """Formats Telegram HTML alert (escapes <, >, & safely for parse_mode='HTML')."""
    esc = html.escape
    ko_ist = datetime.fromtimestamp(pick["start_ts"], tz=IST).strftime("%H:%M IST")
    badge_line = " | ".join(esc(b) for b in pick["badges"]) if pick["badges"] else "Standard Locked"

    if pick["status"] == "RECHECK":
        return (
            f"⏳ <b>WATCHLIST — RE-CHECK AT {esc(pick['recheck_ist'])}</b>\n"
            f"<i>(Earlier match still live — wait for final score)</i>\n\n"
            f"🏓 <b>{esc(pick['home'])} vs {esc(pick['away'])}</b>\n"
            f"🏆 {esc(pick['league'])} | 🕒 {ko_ist}\n"
            f"🎯 {esc(pick['outcome'])} @ <b>{pick['odd']:.2f}</b> | EV: <b>+{pick['avg_ev']:.1f}%</b>"
        )

    header = "🔥 <b>TIER 1 BET (₹200)</b>" if pick["tier"] == 1 else "⚡ <b>TIER 2 BET (₹100)</b>"
    return (
        f"{header}\n"
        f"🏓 <b>{esc(pick['home'])} vs {esc(pick['away'])}</b>\n"
        f"🏆 {esc(pick['league'])} | 🕒 {ko_ist}\n\n"
        f"🎯 Pick: <b>{esc(pick['outcome'])}</b> @ <b>{pick['odd']:.2f}</b>\n"
        f"💰 Stake: <b>₹{pick['stake']:.0f}</b>\n"
        f"📊 V22: {pick['p22']}% | V23: {pick['p23']}% | Avg: <b>{pick['avg_p']}%</b>\n"
        f"📈 EV: <b>+{pick['avg_ev']:.1f}%</b> (Min +{pick['min_ev']:.1f}% | Std {pick['std_p']}%)\n"
        f"🏷️ {badge_line}"
    )


def log_clv_snapshot(db_path: str, match_id: str, outcome: str, alert_odd: float, closing_odd: float | None = None):
    """Stores alert odds & updates Closing Line Value (CLV%) right before kickoff."""
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS clv_tracker (
            match_id TEXT, outcome TEXT, alert_odd REAL,
            closing_odd REAL, clv_pct REAL, updated_at TEXT,
            PRIMARY KEY (match_id, outcome)
        )
        """
    )
    now_iso = datetime.now(IST).isoformat(timespec="seconds")
    if closing_odd and closing_odd > 1.01:
        clv_pct = round(((alert_odd / closing_odd) - 1.0) * 100.0, 2)
        conn.execute(
            "UPDATE clv_tracker SET closing_odd=?, clv_pct=?, updated_at=? WHERE match_id=? AND outcome=?",
            (closing_odd, clv_pct, now_iso, str(match_id), outcome),
        )
    else:
        conn.execute(
            "INSERT OR IGNORE INTO clv_tracker (match_id, outcome, alert_odd, updated_at) VALUES (?, ?, ?, ?)",
            (str(match_id), outcome, alert_odd, now_iso),
        )
    conn.commit()
    conn.close()