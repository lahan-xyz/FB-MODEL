"""
Persist recent match results to data/processed/recent_results.csv.

Results come from football-charts.com (via fixtures_extra.fetch_results).
Used by calibrate.py to fill gaps where football-data.co.uk's NOR/SWZ
feeds lag. NOT used for training.

Usage:
  python fetch_results.py              # last 14 days
  python fetch_results.py --days 30
"""
import argparse
from pathlib import Path

import pandas as pd

from fixtures_extra import fetch_results

PROCESSED = Path(__file__).resolve().parent / "data" / "processed"
OUT = PROCESSED / "recent_results.csv"
SCHEMA = ["date", "league", "home_team", "away_team",
          "home_goals", "away_goals", "source"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    args = ap.parse_args()

    print(f"Fetching results, last {args.days} days...")
    df = fetch_results(days_back=args.days)
    if len(df) == 0:
        print("  no finished matches found for covered leagues")
        return

    print(f"  {len(df)} finished matches in window")
    for lg, g in df.groupby("league"):
        print(f"    {lg}: {len(g)}")

    # Merge with existing history (keep latest on conflict)
    if OUT.exists():
        old = pd.read_csv(OUT, parse_dates=["date"])
        df = pd.concat([old, df], ignore_index=True).drop_duplicates(
            subset=["league", "date", "home_team", "away_team"], keep="last"
        ).reset_index(drop=True)

    df = df[SCHEMA].sort_values(["league", "date"]).reset_index(drop=True)
    df.to_csv(OUT, index=False)
    print(f"  wrote {OUT} ({len(df)} rows total)")


if __name__ == "__main__":
    main()
