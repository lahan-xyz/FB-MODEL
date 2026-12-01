"""
Fetch recent match results from FotMob for calibration freshness.

football-data.co.uk updates Eredivisie within ~2 days but the NOR/SWZ
"all-seasons" files lag 3-7 days. To keep calibrate.py current, we also
query FotMob for finished results over the last N days.

This file is NOT used for training. Training stays purely on
football-data.co.uk (authoritative + reproducible). Only calibrate.py
reads recent_results.csv, and only to fill gaps where matches.csv is stale.

Usage:
  python fetch_results.py              # last 14 days
  python fetch_results.py --days 7
  python fetch_results.py --debug      # dump raw FotMob structure for one day
"""
import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from fixtures_extra import FOTMOB_URL, _get_json, _match_league, _canon_team

PROCESSED = Path(__file__).resolve().parent / "data" / "processed"
OUT = PROCESSED / "recent_results.csv"
SCHEMA = ["date", "league", "home_team", "away_team",
          "home_goals", "away_goals", "source"]


def _team_lists_from_features():
    """Team-name ground truth from features.csv (not the possibly-stale pickle)."""
    f = PROCESSED / "features.csv"
    if not f.exists():
        return [], {}
    df = pd.read_csv(f)
    known = sorted(set(df["home_team"].dropna()) | set(df["away_team"].dropna()))
    return known, {t.lower(): t for t in known}


def _extract_result(match):
    """Return (home_goals, away_goals) or None if not finished/scoreable."""
    status = match.get("status") or {}
    if not status.get("finished"):
        return None

    hs = (match.get("home") or {}).get("score")
    as_ = (match.get("away") or {}).get("score")
    if hs is not None and as_ is not None:
        return int(hs), int(as_)

    # Fallback: some response shapes only have status.scoreStr = "2 - 1"
    score_str = status.get("scoreStr") or ""
    if "-" in score_str:
        try:
            parts = score_str.split("-")
            return int(parts[0].strip()), int(parts[1].strip())
        except Exception:
            return None
    return None


def _fotmob_day_results(day, known, lower_map):
    url = FOTMOB_URL.format(yyyymmdd=day.strftime("%Y%m%d"))
    data = _get_json(url)
    leagues = data.get("leagues") or []
    if isinstance(leagues, dict):
        leagues = leagues.get("leagues") or []
    rows = []
    for lg in leagues:
        cc = lg.get("ccode") or lg.get("countryCode") or lg.get("country")
        league = _match_league(lg.get("name"), cc)
        if not league:
            continue
        for m in (lg.get("matches") or []):
            res = _extract_result(m)
            if res is None:
                continue
            hs, as_ = res
            home = ((m.get("home") or {}).get("name") or "").strip()
            away = ((m.get("away") or {}).get("name") or "").strip()
            if not home or not away:
                continue
            rows.append({
                "date":       day,
                "league":     league,
                "home_team":  _canon_team(home, known, lower_map),
                "away_team":  _canon_team(away, known, lower_map),
                "home_goals": hs,
                "away_goals": as_,
                "source":     "fotmob",
            })
    return rows


def fetch(days_back=14):
    known, lower_map = _team_lists_from_features()
    end = date.today()
    start = end - timedelta(days=days_back)
    rows = []
    d = start
    while d <= end:
        try:
            rows.extend(_fotmob_day_results(d, known, lower_map))
        except Exception as e:
            print(f"  {d}: {type(e).__name__}: {e}")
        d += timedelta(days=1)
    if not rows:
        return pd.DataFrame(columns=SCHEMA)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["league", "date"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--debug", action="store_true",
                    help="dump raw FotMob response for today and exit")
    args = ap.parse_args()

    if args.debug:
        url = FOTMOB_URL.format(yyyymmdd=date.today().strftime("%Y%m%d"))
        print("FotMob debug: " + url)
        data = _get_json(url)
        leagues = data.get("leagues") or []
        print(f"  {len(leagues)} league groups")
        for lg in leagues[:3]:
            name = lg.get("name")
            cc = lg.get("ccode")
            ms = lg.get("matches") or []
            print(f"  {cc}/{name}: {len(ms)} matches")
            if ms:
                m = ms[0]
                slim = {
                    "home": m.get("home"),
                    "away": m.get("away"),
                    "status": m.get("status"),
                }
                import json
                print("    sample: " + json.dumps(slim, indent=2))
        return

    print(f"Fetching results from FotMob, last {args.days} days...")
    df = fetch(args.days)
    if len(df) == 0:
        print("  no finished matches found for covered leagues")
        return

    print(f"  {len(df)} finished matches in window")
    for lg, g in df.groupby("league"):
        print(f"    {lg}: {len(g)}")

    # Merge with existing file (preserve history, latest wins on conflict)
    if OUT.exists():
        old = pd.read_csv(OUT, parse_dates=["date"])
        df = pd.concat([old, df], ignore_index=True).drop_duplicates(
            subset=["league", "date", "home_team", "away_team"], keep="last"
        ).reset_index(drop=True)

    df = df.sort_values(["league", "date"]).reset_index(drop=True)
    df.to_csv(OUT, index=False)
    print(f"  wrote {OUT} ({len(df)} rows total)")

    # Sanity: any names still unmatched?
    known, _ = _team_lists_from_features()
    unknown = set(df["home_team"]) | set(df["away_team"])
    unknown = sorted(unknown - set(known))
    if unknown:
        print(f"  warning: {len(unknown)} team names not in features.csv:")
        for t in unknown[:10]:
            print(f"    {t}")
        print("  (add to TEAM_ALIASES in fixtures_extra.py if relevant)")


if __name__ == "__main__":
    main()
