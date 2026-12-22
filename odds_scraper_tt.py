import re
import urllib.parse
from curl_cffi import requests as cffi_requests


def _extract_game_id_and_host(url: str):
    parsed = urllib.parse.urlparse(url.strip())
    host = f"{parsed.scheme}://{parsed.netloc}"
    matches = re.findall(r"/(\d{6,12})(?:-|/|$)", parsed.path)
    if not matches:
        raise ValueError("Could not find numeric Game ID in 1xLite URL.")
    return host, matches[-1], "/live/" in parsed.path.lower()


def _fetch_game_json(url: str, headless: bool = False) -> dict:
    host, game_id, is_live = _extract_game_id_and_host(url)
    qs = f"id={game_id}&lng=en&cfview=0&isSubGames=true&GroupEvents=true&allEventsGroupSubGames=true&countevents=1500&grMode=4"
    order = ["LiveFeed", "LineFeed"] if is_live else ["LineFeed", "LiveFeed"]
    api_paths = [f"{p}/{f}/GetGameZip?{qs}" for f in order for p in ("/service-api", "")]

    headers = {
        "Referer": url,
        "Accept": "application/json, text/plain, */*",
        "X-Requested-With": "XMLHttpRequest",
    }
    with cffi_requests.Session(impersonate="chrome") as s:
        for path in api_paths:
            try:
                r = s.get(f"{host}{path}", headers=headers, timeout=10)
                if r.status_code == 200 and r.text.strip().startswith("{"):
                    data = r.json()
                    if data and data.get("Value"):
                        return data["Value"]
            except Exception:
                continue
    return {}


def scrape_1xlite_tt_odds(url: str, home_team: str = "", away_team: str = "", headless: bool = False) -> dict:
    """
    Extracts Moneyline, Sets Handicap (-1.5 / +1.5 / +2.5 Sets), and Total Sets (Over/Under 3.5 & 4.5)
    for Table Tennis (sports=10) directly via curl_cffi.
    """
    odds, _ = scrape_1xlite_tt_odds_with_meta(url, home_team, away_team, headless=headless)
    return odds


def scrape_1xlite_tt_odds_with_meta(url: str, home_team: str = "", away_team: str = "", headless: bool = False) -> tuple:
    """
    Returns (odds_dict, meta_dict) where meta_dict stores the raw 1xLite coupon event payload
    needed to generate a 1xLite booking code.
    """
    _, game_id, is_live = _extract_game_id_and_host(url)
    val = _fetch_game_json(url, headless=headless)
    if not val:
        return {}, {}

    mapped, meta = {}, {}
    kind = 1 if is_live else 3  # 1 = Live, 3 = Line (Pre-match)
    real_gid = int(val.get("I") or game_id)

    def _put(key: str, c_val: float, t_id: int, p_val: float, g_id: int):
        mapped[key] = c_val
        meta[key] = {
            "GameId": real_gid,
            "Type": int(t_id),
            "Param": float(p_val),
            "Coef": float(c_val),
            "Kind": kind,
            "GroupId": int(g_id),
        }

    for group in val.get("GE", []):
        g_id = group.get("G")
        for sub in group.get("E", []):
            for ev in sub:
                t_id = ev.get("T")
                coef = ev.get("C")
                param = ev.get("P", 0.0)
                try:
                    c_float = float(coef)
                    p_val = round(float(param), 1) if param not in (None, "") else 0.0
                except (TypeError, ValueError):
                    continue
                if c_float <= 1.0:
                    continue
                c_val = round(c_float, 2)

                # Match Winner (Moneyline)
                if g_id == 1:
                    if t_id == 1:
                        _put("Moneyline | Home ML", c_val, t_id, p_val, g_id)
                    elif t_id == 3:
                        _put("Moneyline | Away ML", c_val, t_id, p_val, g_id)
                elif g_id == 101:
                    if t_id == 401 and "Moneyline | Home ML" not in mapped:
                        _put("Moneyline | Home ML", c_val, t_id, p_val, g_id)
                    elif t_id == 402 and "Moneyline | Away ML" not in mapped:
                        _put("Moneyline | Away ML", c_val, t_id, p_val, g_id)

                # Sets Handicap (-1.5, +1.5, +2.5 Sets) — 1xLite TT Group 7099
                elif g_id in (7099, 109, 908, 2854) and p_val in (-1.5, 1.5, 2.5):
                    sign_p = f"{p_val:+.1f}"
                    if t_id in (5749, 732, 1571, 3829):
                        _put(f"Set Handicap | Home {sign_p} Sets", c_val, t_id, p_val, g_id)
                    elif t_id in (5750, 733, 1572, 3830):
                        _put(f"Set Handicap | Away {sign_p} Sets", c_val, t_id, p_val, g_id)

                # Total Sets (Over/Under 3.5 & 4.5 Sets) — 1xLite TT Group 2604
                elif g_id == 2604 and p_val in (3.5, 4.5):
                    if t_id == 3150:
                        _put(f"Total Sets | Over {p_val:.1f} Sets", c_val, t_id, p_val, g_id)
                    elif t_id == 3151:
                        _put(f"Total Sets | Under {p_val:.1f} Sets", c_val, t_id, p_val, g_id)

    return mapped, meta


def create_1xlite_booking_code(base_url: str, legs_meta: list) -> tuple:
    """
    Posts selected legs to 1xLite v3's LiveBet/Open/SaveCoupon API to generate a shareable booking code.
    Works for both Live (Kind=1) and Pre-match (Kind=3) slips.
    """
    parsed = urllib.parse.urlparse(base_url.strip())
    host = f"{parsed.scheme}://{parsed.netloc}"

    events = []
    for m in legs_meta:
        if not m:
            continue
        events.append({
            "GameId": int(m["GameId"]),
            "Type": int(m["Type"]),
            "Param": float(m["Param"]),
            "Coef": float(m["Coef"]),
            "Kind": int(m.get("Kind", 1)),
            "PlayerId": 0,
            "InstrumentId": 0,
            "Expired": 0,
            "SportId": 10,
        })

    if not events:
        return "", "No valid event metadata found for booking code."

    payload = {
        "UserId": 0,
        "Events": events,
        "Lng": "en",
        "CfView": 0,
        "Vid": 1 if len(events) > 1 else 0,  # 1 = Accumulator, 0 = Single
        "CheckCf": 0,
        "Summ": 0,
        "partner": 71,
        "Group": 413,
        "Country": 71,
        "Currency": 99,
        "Source": 0,
    }

    headers = {
        "Referer": base_url,
        "Origin": host,
        "Content-Type": "application/json",
        "Accept": "application/json, text/plain, */*",
        "X-Requested-With": "XMLHttpRequest",
    }

    save_url = f"{host}/service-api/LiveBet/Open/SaveCoupon"
    update_url = f"{host}/service-api/LiveBet-update/Open/UpdateCoupon"

    with cffi_requests.Session(impersonate="chrome") as s:
        try:
            r = s.post(save_url, json=payload, headers=headers, timeout=10)
            if r.status_code == 200 and r.text.strip().startswith("{"):
                data = r.json()
                if data.get("Success") and data.get("Value"):
                    return str(data["Value"]), "✅ Booking code generated!"
        except Exception:
            pass

        # Fallback: run UpdateCoupon first to hydrate full server fields, then SaveCoupon
        try:
            ru = s.post(update_url, json=payload, headers=headers, timeout=10)
            if ru.status_code == 200 and ru.text.strip().startswith("{"):
                u_data = ru.json()
                if u_data.get("Success") and isinstance(u_data.get("Value"), dict):
                    rs = s.post(save_url, json=u_data["Value"], headers=headers, timeout=10)
                    if rs.status_code == 200 and rs.text.strip().startswith("{"):
                        s_data = rs.json()
                        if s_data.get("Success") and s_data.get("Value"):
                            return str(s_data["Value"]), "✅ Booking code generated (via UpdateCoupon)!"
        except Exception as e:
            return "", f"Booking code error: {e}"

    return "", "Could not generate booking code (market may have just suspended)."