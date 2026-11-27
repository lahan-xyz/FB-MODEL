"""
Extract O/U 2.5 closing odds from the raw football-data.co.uk files,
canonicalizing team names / dates / leagues exactly the way clean.py did,
so a merge on (league, date, home_team, away_team) lines up 100%.

Odds policy: per-row fallthrough Pinnacle > Bet365 > Avg > Max (closing).
Output: data/processed/markets.csv  columns =
    league, date, home_team, away_team, over25_odds, under25_odds
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(__file__).parent / "data" / "raw"
OUT = Path(__file__).parent / "data" / "processed"

OVER_COLS  = ["PC>2.5", "B365C>2.5", "AvgC>2.5", "MaxC>2.5"]
UNDER_COLS = ["PC<2.5", "B365C<2.5", "AvgC<2.5", "MaxC<2.5"]


def find(df, candidates):
    low = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    return None


def pick_per_row(df, cols):
    out = pd.Series(np.nan, index=df.index)
    for c in cols:
        col = find(df, [c])
        if col:
            s = pd.to_numeric(df[col], errors="coerce")
            mask = out.isna() & s.notna()
            out[mask] = s[mask]
    return out


def parse_date(s):
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            return pd.to_datetime(s, format=fmt, errors="coerce")
        except Exception:
            continue
    return pd.to_datetime(s, errors="coerce")


def extract(df, league):
    out = pd.DataFrame()
    out["date"]       = parse_date(df[find(df, ["Date"])])
    out["home_team"]  = df[find(df, ["HomeTeam", "Home"])]
    out["away_team"]  = df[find(df, ["AwayTeam", "Away"])]
    out["over25_odds"]  = pick_per_row(df, OVER_COLS)
    out["under25_odds"] = pick_per_row(df, UNDER_COLS)
    out["league"] = league
    return out


def main():
    frames = []
    for path in sorted(RAW.glob("N1_*.csv")):
        df = pd.read_csv(path, encoding="utf-8-sig")
        df.columns = [c.strip() for c in df.columns]
        frames.append(extract(df, "Eredivisie"))
        print("N1 " + path.stem + ": " + str(len(df)) + " rows")

    for code, name in [("NOR", "Eliteserien"), ("SWZ", "SwissSuperLeague")]:
        path = RAW / (code + "_all.csv")
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        df.columns = [c.strip() for c in df.columns]
        frames.append(extract(df, name))
        print(code + ": " + str(len(df)) + " rows")

    m = pd.concat(frames, ignore_index=True)
    before = len(m)
    m = m.dropna(subset=["date", "home_team", "away_team"])
    m = m[(m["over25_odds"] > 1) & (m["under25_odds"] > 1)]

    print()
    print("Total: " + str(before) + "  kept with O/U odds: " + str(len(m)))
    print()
    print("Coverage by league:")
    for lg, g in m.groupby("league"):
        print("  " + lg + ": " + str(len(g)))
    print()
    print("Date range per league:")
    for lg, g in m.groupby("league"):
        print("  " + lg + ": " + str(g["date"].min().date()) + " .. " +
              str(g["date"].max().date()))

    m = m.sort_values(["league", "date"]).reset_index(drop=True)
    m.to_csv(OUT / "markets.csv", index=False)
    print()
    print("Wrote " + str(OUT / "markets.csv"))


if __name__ == "__main__":
    main()
