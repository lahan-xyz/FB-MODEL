"""
Supplementary fixture + result source via football-charts.com API.

Free, no key for 300 req/day per IP. Replaces the previous FotMob +
Sofascore path, which both broke in December 2026 (FotMob x-mas signature
requirement, Sofascore Cloudflare + x-requested-with).

Public API:
  fetch_extra_fixtures(days_ahead=14, known_teams=None) -> fixtures DataFrame
  fetch_results(days_back=14, known_teams=None)         -> results DataFrame

Response shapes differ between endpoints (verified Dec 2026):
  fixtures: {home_team, away_team, match_date, time, status, ...}
  results:  {homeTeam, awayTeam, date, time, score: "H:A", ...}
"""
import argparse
import json
import pickle
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parent / "data" / "processed"
MODEL_PKL = PROCESSED / "dc_model.pkl"
BASE_URL = "https://footballcharts-backend.onrender.com/api/v1"
UA = "Mozilla/5.0 (compatible; FB-MODEL/1.0)"

# Canonical league name -> football-charts slug (from GET /leagues/)
LEAGUE_SLUGS = {
    "Eredivisie":       "holland1",
    "Eliteserien":      "norway",
    "SwissSuperLeague": "swiss1",
}
SLUG_TO_LEAGUE = {v: k for k, v in LEAGUE_SLUGS.items()}


# --------------------------------------------------------------- utilities
def _get_json(url, timeout=20):
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Accept": "application/json",
    })
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _current_season(slug):
    """norway uses '2026', the split-year leagues use '2026-2027'."""
    today = date.today()
    if slug == "norway":
        return str(today.year)
    start = today.year if today.month >= 7 else today.year - 1
    return f"{start}-{start + 1}"


def _known_teams():
    if not MODEL_PKL.exists():
        return [], {}
    try:
        with MODEL_PKL.open("rb") as f:
            teams = list(pickle.load(f).teams_)
        return teams, {t.lower(): t for t in teams}
    except Exception:
        return [], {}


def _match_team(name, known, lower_map):
    if not name:
        return name
    if name in known:
        return name
    low = name.strip().lower()
    if low in lower_map:
        return lower_map[low]
    for k in known:
        if k.lower() in low or low in k.lower():
            return k
    from difflib import get_close_matches
    m = get_close_matches(name, known, n=1, cutoff=0.72)
    return m[0] if m else name


# ------------------------------------------------------------- fixtures
def _parse_fixture(m, league, known, lower_map):
    home = (m.get("home_team") or "").strip()
    away = (m.get("away_team") or "").strip()
    if not home or not away:
        return None
    # Skip anything not scheduled (live/finished)
    status = (m.get("status") or "").lower()
    if status and status not in ("scheduled", "notstarted", "not_started"):
        return None
    raw_date = m.get("match_date") or m.get("date") or ""
    try:
        dt = pd.to_datetime(raw_date)
    except Exception:
        return None
    return {
        "div":       league,
        "league":    league,
        "home_team": _match_team(home, known, lower_map),
        "away_team": _match_team(away, known, lower_map),
        "date":      dt,
        "time":      (m.get("time") or "")[:5],
    }


def fetch_extra_fixtures(days_ahead=14, known_teams=None):
    """Return DataFrame [div, league, home_team, away_team, date, time]."""
    known = known_teams if known_teams is not None else _known_teams()[0]
    lower_map = {t.lower(): t for t in known}

    today = date.today()
    horizon = today + timedelta(days=days_ahead)
    rows = []

    for league, slug in LEAGUE_SLUGS.items():
        url = f"{BASE_URL}/leagues/{slug}/fixtures/"
        try:
            payload = _get_json(url)
        except Exception as e:
            print(f"  {league}: {type(e).__name__}: {e}")
            continue
        matches = payload.get("matches") if isinstance(payload, dict) else payload
        matches = matches or []
        kept = 0
        for m in matches:
            row = _parse_fixture(m, league, known, lower_map)
            if row is None:
                continue
            if today <= row["date"].date() <= horizon:
                rows.append(row)
                kept += 1
        print(f"  {league}: {kept} upcoming in window")

    if not rows:
        return pd.DataFrame(columns=["div", "league", "home_team",
                                     "away_team", "date", "time"])
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.drop_duplicates(
        subset=["league", "date", "home_team", "away_team"]
    ).sort_values(["league", "date"]).reset_index(drop=True)


# ------------------------------------------------------------- results
def _parse_result(m, league, known, lower_map):
    # Results endpoint uses camelCase and 'score: "H:A"'
    home = (m.get("homeTeam") or m.get("home_team") or "").strip()
    away = (m.get("awayTeam") or m.get("away_team") or "").strip()
    if not home or not away:
        return None

    raw_date = m.get("date") or m.get("match_date") or ""
    try:
        dt = pd.to_datetime(raw_date)
    except Exception:
        return None

    score = m.get("score")
    if not isinstance(score, str) or ":" not in score:
        return None
    try:
        hg, ag = score.split(":")
        hg, ag = int(hg.strip()), int(ag.strip())
    except Exception:
        return None

    return {
        "date":       dt,
        "league":     league,
        "home_team":  _match_team(home, known, lower_map),
        "away_team":  _match_team(away, known, lower_map),
        "home_goals": hg,
        "away_goals": ag,
        "source":     "football-charts",
    }


def fetch_results(days_back=14, known_teams=None):
    """Return DataFrame [date, league, home_team, away_team, home_goals,
    away_goals, source] with finished matches over the last N days."""
    known = known_teams if known_teams is not None else _known_teams()[0]
    lower_map = {t.lower(): t for t in known}
    cutoff = pd.Timestamp(date.today() - timedelta(days=days_back))

    rows = []
    for league, slug in LEAGUE_SLUGS.items():
        season = _current_season(slug)
        url = f"{BASE_URL}/leagues/{slug}/results/?season={season}"
        try:
            payload = _get_json(url)
        except Exception as e:
            print(f"  {league} ({season}): {type(e).__name__}: {e}")
            continue
        matches = payload.get("matches") if isinstance(payload, dict) else payload
        matches = matches or []
        kept = 0
        for m in matches:
            row = _parse_result(m, league, known, lower_map)
            if row is None:
                continue
            if row["date"] >= cutoff:
                rows.append(row)
                kept += 1
        print(f"  {league}: {kept} results in window (season {season})")

    if not rows:
        return pd.DataFrame(columns=["date", "league", "home_team",
                                     "away_team", "home_goals",
                                     "away_goals", "source"])
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.drop_duplicates(
        subset=["league", "date", "home_team", "away_team"], keep="last"
    ).sort_values(["league", "date"]).reset_index(drop=True)


# ------------------------------------------------------------- utilities
def list_leagues():
    data = _get_json(f"{BASE_URL}/leagues/")
    leagues = data.get("leagues") if isinstance(data, dict) else data
    for lg in leagues or []:
        country = lg.get("country") or ""
        name = lg.get("name") or ""
        key = lg.get("league") or ""
        seasons = lg.get("seasons") or []
        print(f"  {country:15s} {name:30s} key={key:12s} seasons={seasons[:2]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--results", action="store_true")
    ap.add_argument("--list-leagues", action="store_true")
    args = ap.parse_args()

    if args.list_leagues:
        list_leagues()
        raise SystemExit(0)

    if args.results:
        df = fetch_results(args.days)
        print()
        print(f"Fetched {len(df)} results:")
    else:
        df = fetch_extra_fixtures(args.days)
        print()
        print(f"Fetched {len(df)} fixtures:")

    if len(df):
        print(df.to_string(index=False))
