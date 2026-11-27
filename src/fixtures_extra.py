"""
Supplementary fixture source for NOR Eliteserien + SWZ Swiss Super League.

Neither league lives in football-data.co.uk's main fixtures.csv. This
module pulls them from date-based public endpoints that require no league
ID and no auth key:

  Primary:  Sofascore   GET /sport/football/scheduled-events/{YYYY-MM-DD}
  Fallback: FotMob      GET /api/data/matches?date=YYYYMMDD

Both return every football match for that date; we filter by tournament
name and optionally fuzzy-match team names against the fitted model's
teams_ list so downstream prediction doesn't fall back to neutral priors
for "Molde FK" when the model knows "Molde".

Run standalone:
  python fixtures_extra.py               # dump 14 days ahead
  python fixtures_extra.py --days 7
  python fixtures_extra.py --dump-teams  # print model team list
"""
import argparse
import json
import pickle
import urllib.request

try:
    from curl_cffi import Session as _CurlSession
    _CURL_AVAILABLE = True
except Exception:
    _CURL_AVAILABLE = False
from datetime import datetime, timedelta, timezone
from difflib import get_close_matches
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).parent / "data" / "processed"
MODEL_PKL = PROCESSED / "dc_model.pkl"

# Fixture-source tournament name -> canonical league name used in features.csv
# Sofascore scheduled-events endpoint is 403-locked on many networks
# even with curl_cffi Chrome impersonation. Flip to True to retry.
SOFASCORE_ENABLED = False

TARGET_LEAGUES = {
    "eliteserien":         "Eliteserien",
    "super league":        "SwissSuperLeague",
    "swiss super league":  "SwissSuperLeague",
    "switzerland super league": "SwissSuperLeague",
}

# Manual alias table for known stubborn names (extend as you see [!] flags)
TEAM_ALIASES = {
    "bodø/glimt":            "Bodo/Glimt",
    "bodo/glimt":            "Bodo/Glimt",
    "fc basel 1893":         "Basel",
    "fc basel":              "Basel",
    "servette fc":           "Servette",
    "grasshopper club zürich": "Grasshoppers",
    "grasshopper club zurich": "Grasshoppers",
    "bsc young boys":        "Young Boys",
    "bsc young boys ":       "Young Boys",
    "fc lugano":             "Lugano",
    "fc luzern":             "Luzern",
    "fc st. gallen 1879":    "St. Gallen",
    "fc st gallen":          "St. Gallen",
    "fc sion":               "Sion",
    "fc winterthur":         "Winterthur",
    "fc zurich":             "Zurich",
    "fc zürich":             "Zurich",
    "lausanne-sport":        "Lausanne",
    "lausanne sport":        "Lausanne",
    "yverdon sport fc":      "Yverdon",
    "fc vaduz":              "Vaduz",
    "molde fk":              "Molde",
    "sk brann":              "Brann",
    "brann":                 "Brann",
    "viking fk":             "Viking",
    "rosenborg bk":          "Rosenborg",
    "rosenborg":             "Rosenborg",
    "fk bodø/glimt":         "Bodo/Glimt",
    "fk bodo/glimt":         "Bodo/Glimt",
    "tromsø il":             "Tromso",
    "tromso idrettslag":     "Tromso",
    "sarpsborg 08 ff":       "Sarpsborg 08",
    "sarpsborg 08":          "Sarpsborg 08",
    "strømsgodset if":       "Stromsgodset",
    "stromsgodset if":       "Stromsgodset",
    "lillestrøm sk":         "Lillestrom",
    "lillestrom sk":         "Lillestrom",
    "odd bk":                "Odd",
    "odds bk":               "Odd",
    "haugesund":             "Haugesund",
    "fk haugesund":          "Haugesund",
    "sandefjord fotball":    "Sandefjord",
    "kfum oslo":             "KFUM Oslo",
    "kfum-kameratene oslo":  "KFUM Oslo",
    "fredrikstad fk":        "Fredrikstad",
    "kristiansund bk":       "Kristiansund",
    "mfk":                   "Molde",
    "hamarkameratene":       "HamKam",
    "hamkam":                "HamKam",
    "ham-kam":               "HamKam",
}

UA = ("Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Mobile Safari/537.36")

SOFASCORE_URL = "https://api.sofascore.com/api/v1/sport/football/scheduled-events/{day}"
FOTMOB_URL    = "https://www.fotmob.com/api/data/matches?date={yyyymmdd}"


# --------------------------------------------------------------- utilities
_CURL_SESSION = None


def _get_session():
    """Persistent curl_cffi Session — reuses connection pool, cookies, TLS tickets."""
    global _CURL_SESSION
    if _CURL_SESSION is None and _CURL_AVAILABLE:
        _CURL_SESSION = _CurlSession(
            impersonate="chrome",
            # dns=["8.8.8.8", "1.1.1.1"],   # uncomment if 403 persists; may break some networks
        )
    return _CURL_SESSION


def _get_json(url, timeout=15):
    """Fetch JSON. curl_cffi (Chrome TLS fingerprint) first, urllib fallback."""
    if _CURL_AVAILABLE:
        try:
            sess = _get_session()
            r = sess.get(url, timeout=timeout, allow_redirects=True)
            if r.status_code == 200:
                return r.json()
            raise RuntimeError("HTTP " + str(r.status_code))
        except Exception:
            pass  # fall through to urllib

    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Accept": "application/json",
        "Accept-Language": "en-US,en;q=0.9",
    })
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _match_league(name, country=None):
    """Return canonical league name, gated by country when available.

    country is a 3-letter code ('SUI', 'NOR') or full name ('Switzerland',
    'Norway') depending on the source. Name-only matching is a last resort
    because 'super league' alone matches Greek/Indian/Indonesian leagues.
    """
    n = (name or "").strip().lower()
    c = (country or "").strip().lower()
    if not n:
        return None

    # Swiss Super League -- require Switzerland
    if ("switzerland" in c or c == "sui") and ("super league" in n or "superleague" in n):
        return "SwissSuperLeague"
    # Norwegian Eliteserien -- require Norway
    if ("norway" in c or c == "nor") and "eliteserien" in n:
        return "Eliteserien"

    # Country is present but not a target -> reject
    if c:
        return None

    # No country info at all -> name-only fallback (risky, but only path)
    for needle, mapped in TARGET_LEAGUES.items():
        if needle in n:
            return mapped
    return None


def _known_teams_from_model():
    if not MODEL_PKL.exists():
        return []
    try:
        with MODEL_PKL.open("rb") as f:
            return list(pickle.load(f).teams_)
    except Exception:
        return []


def _canon_team(name, known, lower_map):
    if not name:
        return name
    low = name.strip().lower()
    if low in TEAM_ALIASES:
        return TEAM_ALIASES[low]
    if name in known:
        return name
    if low in lower_map:
        return lower_map[low]
    # substring either way
    for k in known:
        kl = k.lower()
        if kl in low or low in kl:
            return k
    # fuzzy fallback
    matches = get_close_matches(name, known, n=1, cutoff=0.72)
    return matches[0] if matches else name


def _normalize_names(df, known):
    if len(df) == 0 or not known:
        return df
    lower_map = {t.lower(): t for t in known}
    df = df.copy()
    df["home_team"] = df["home_team"].map(lambda s: _canon_team(s, known, lower_map))
    df["away_team"] = df["away_team"].map(lambda s: _canon_team(s, known, lower_map))
    return df


# --------------------------------------------------------------- Sofascore
def _sofascore_day(day):
    if not SOFASCORE_ENABLED:
        raise RuntimeError("Sofascore disabled (set SOFASCORE_ENABLED = True to retry)")
    url = SOFASCORE_URL.format(day=day.isoformat())
    data = _get_json(url)
    out = []
    for ev in (data.get("events") or []):
        tour = ev.get("tournament") or {}
        cat  = tour.get("category") or {}
        league = _match_league(tour.get("name"), cat.get("name"))
        if not league:
            continue
        home = ((ev.get("homeTeam") or {}).get("name") or "").strip()
        away = ((ev.get("awayTeam") or {}).get("name") or "").strip()
        if not home or not away:
            continue
        ts = ev.get("startTimestamp")
        if ts:
            dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone()
        else:
            dt = datetime.combine(day, datetime.min.time())
        out.append({
            "div":       league,
            "league":    league,
            "home_team": home,
            "away_team": away,
            "date":      dt.replace(tzinfo=None),
            "time":      dt.strftime("%H:%M"),
        })
    return out


# --------------------------------------------------------------- FotMob
def _fotmob_day(day):
    url = FOTMOB_URL.format(yyyymmdd=day.strftime("%Y%m%d"))
    data = _get_json(url)
    leagues = data.get("leagues") or []
    if isinstance(leagues, dict):           # defensive: some versions wrap
        leagues = leagues.get("leagues") or []
    out = []
    for lg in leagues:
        cc = lg.get("ccode") or lg.get("countryCode") or lg.get("country")
        league = _match_league(lg.get("name"), cc)
        if not league:
            continue
        for m in (lg.get("matches") or []):
            home = ((m.get("home") or {}).get("name") or "").strip()
            away = ((m.get("away") or {}).get("name") or "").strip()
            if not home or not away:
                continue
            status = m.get("status") or {}
            utc = status.get("utcTime")
            t_str = ""
            if utc:
                try:
                    dt = datetime.fromisoformat(utc.replace("Z", "+00:00"))
                    dt = dt.astimezone()
                    t_str = dt.strftime("%H:%M")
                except Exception:
                    t_str = (m.get("time") or "")[:5]
            else:
                t_str = (m.get("time") or "")[:5]
            out.append({
                "div":       league,
                "league":    league,
                "home_team": home,
                "away_team": away,
                "date":      day,
                "time":      t_str,
            })
    return out


# --------------------------------------------------------------- public API
def fetch_extra_fixtures(days_ahead=14, known_teams=None):
    """Return DataFrame [div, league, home_team, away_team, date, time]."""
    start = datetime.now().date()
    end   = start + timedelta(days=days_ahead)
    rows = []
    stats = {"sofa_ok": 0, "fotmob_ok": 0, "both_failed": 0}

    d = start
    while d <= end:
        day_rows = []
        try:
            day_rows = _sofascore_day(d)
            if day_rows:
                stats["sofa_ok"] += 1
        except Exception as e:
            if SOFASCORE_ENABLED or d == start:
                print(f"  Sofascore {d}: {type(e).__name__}: {e}"
                      + ("" if SOFASCORE_ENABLED else "  [skipping rest of run]"))
            try:
                day_rows = _fotmob_day(d)
                if day_rows:
                    stats["fotmob_ok"] += 1
            except Exception as e2:
                stats["both_failed"] += 1
                print(f"  FotMob    {d}: {type(e2).__name__}: {e2}")
        rows.extend(day_rows)
        d += timedelta(days=1)

    print(f"  sources: sofa_days={stats['sofa_ok']} "
          f"fotmob_days={stats['fotmob_ok']} "
          f"failed_days={stats['both_failed']}")

    if not rows:
        return pd.DataFrame(columns=["div", "league", "home_team",
                                     "away_team", "date", "time"])

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])          # unify with football-data timestamps
    df = df.drop_duplicates(subset=["league", "date", "home_team", "away_team"])
    df = _normalize_names(df, known_teams or _known_teams_from_model())
    df = df.sort_values(["league", "date", "time"]).reset_index(drop=True)
    return df


# --------------------------------------------------------------- standalone
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--debug", action="store_true",
                    help="dump the first 10 FotMob league groups (no 'matches')")
    ap.add_argument("--dump-teams", action="store_true",
                    help="print the model's known team list and exit")
    args = ap.parse_args()

    if args.debug:
        print("curl_cffi available: " + str(_CURL_AVAILABLE))
        from datetime import date
        url = FOTMOB_URL.format(yyyymmdd=date.today().strftime("%Y%m%d"))
        print("FotMob raw response debug, " + url)
        try:
            data = _get_json(url)
        except Exception as e:
            print("  fetch failed: " + type(e).__name__ + ": " + str(e))
            raise SystemExit(1)
        lg_list = data.get("leagues") or []
        print("  " + str(len(lg_list)) + " league groups")
        for lg in lg_list[:10]:
            slim = {k: v for k, v in lg.items() if k != "matches"}
            print("  " + json.dumps(slim))
        raise SystemExit(0)

    if args.dump_teams:
        teams = _known_teams_from_model()
        if not teams:
            print("model pickle not found at " + str(MODEL_PKL)
                  + " -- run predict_fixtures.py first")
        else:
            print(f"{len(teams)} teams known to the model:")
            for t in teams:
                print("  " + t)
        raise SystemExit(0)

    df = fetch_extra_fixtures(days_ahead=args.days)
    print()
    if len(df) == 0:
        print("no extra fixtures found in the next " + str(args.days) + " days")
    else:
        print(f"Fetched {len(df)} fixtures:")
        print(df.to_string(index=False))
