"""
Fetch upcoming fixtures for the covered leagues and predict each with DC.

Leagues covered (football-data.co.uk division codes):
  N1  -> Eredivisie
  NOR -> Eliteserien
  SWZ -> Swiss Super League

Model is cached to data/processed/dc_model.pkl and reused unless
data/processed/features.csv has changed (mtime check). Pass --no-cache
to force refit.

Outputs:
  data/processed/prediction_logs.json
  data/processed/prediction_logs.txt
"""
import io
import json
import pickle
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_goals import load_data
from dixon_coles import DixonColes
from fixtures_extra import fetch_extra_fixtures

DATA      = Path(__file__).parent / "data"
RAW       = DATA / "raw"
PROCESSED = DATA / "processed"

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"

# Div codes as they appear in fixtures.csv. Aliases are harmless if absent.
LEAGUE_MAP = {
    "N1":                "Eredivisie",
    "NOR":               "Eliteserien",
    "SWZ":               "SwissSuperLeague",
    "Eredivisie":        "Eredivisie",
    "Eliteserien":       "Eliteserien",
    "Super League":      "SwissSuperLeague",
    "Swiss Super League":"SwissSuperLeague",
}

HALF_LIFE_DAYS    = 365.0
TOP_N_SCORELINES  = 5
CACHE_MODEL_PATH  = PROCESSED / "dc_model.pkl"
CACHE_META_PATH   = PROCESSED / "dc_model.meta"
NO_CACHE          = "--no-cache" in sys.argv


# ---------------------------------------------------------------- helpers
def find(df, candidates):
    low = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    return None


def over_prob(m):
    k = m.shape[0]
    xs = np.arange(k)
    return float(m[(xs[:, None] + xs[None, :]) >= 3].sum())


def btts_prob(m):
    return float(1.0 - m[0, :].sum() - m[:, 0].sum() + m[0, 0])


def top_scorelines(m, n):
    flat = np.argsort(m.ravel())[::-1][:n]
    idx = np.unravel_index(flat, m.shape)
    return [(f"{int(i)}-{int(j)}", float(m[i, j])) for i, j in zip(*idx)]


# ---------------------------------------------------------------- model cache
def _features_mtime():
    f = PROCESSED / "features.csv"
    return f.stat().st_mtime if f.exists() else 0.0


def load_or_fit_model(train):
    want_mtime = _features_mtime()

    if not NO_CACHE and CACHE_MODEL_PATH.exists() and CACHE_META_PATH.exists():
        try:
            meta = json.loads(CACHE_META_PATH.read_text())
        except Exception:
            meta = {}
        if meta.get("features_mtime") == want_mtime:
            try:
                with CACHE_MODEL_PATH.open("rb") as f:
                    model = pickle.load(f)
                print("  loaded cached model (" + str(len(model.teams_)) + " teams, "
                      + "fit at " + str(meta.get("fitted_at", "?")) + ")")
                return model
            except Exception as e:
                print("  cache load failed, refitting: " + str(e))

    print("  fitting Dixon-Coles (no valid cache)...")
    model = DixonColes(half_life_days=HALF_LIFE_DAYS).fit(train)
    print("  " + str(len(model.teams_)) + " teams rated")

    try:
        with CACHE_MODEL_PATH.open("wb") as f:
            pickle.dump(model, f)
        CACHE_META_PATH.write_text(json.dumps({
            "features_mtime": want_mtime,
            "fitted_at":      datetime.now().isoformat(timespec="seconds"),
            "n_train":        int(len(train)),
        }))
        print("  cached model -> " + str(CACHE_MODEL_PATH))
    except Exception as e:
        print("  cache write failed: " + str(e))
    return model


# ---------------------------------------------------------------- fixtures
def _parse_fixtures(raw_bytes):
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
    except Exception:
        return None
    df.columns = [c.strip() for c in df.columns]
    if not (find(df, ["Div", "League"]) and find(df, ["HomeTeam", "Home"])):
        return None
    return df


def fetch_fixtures_raw():
    """Return raw parsed DataFrame (unfiltered), plus status string."""
    cache = RAW / "fixtures.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)

    try:
        req = urllib.request.Request(
            FIXTURES_URL, headers={"User-Agent": "Mozilla/5.0 (FB-MODEL/1.0)"}
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read()
        df = _parse_fixtures(raw)
        if df is not None:
            cache.write_bytes(raw)
            return df, "live"
    except Exception as e:
        print("  fetch failed: " + str(e))

    if cache.exists():
        df = _parse_fixtures(cache.read_bytes())
        if df is not None:
            return df, "cache"
    return None, "none"


def diagnose(raw_df):
    if raw_df is None or len(raw_df) == 0:
        print("  (no raw fixtures to diagnose)")
        return
    div_c = find(raw_df, ["Div", "League"])
    if not div_c:
        print("  no Div/League column found")
        return
    counts = raw_df[div_c].astype(str).str.strip().value_counts()
    print("  Div codes in fixtures.csv (raw, before filtering): " + str(len(counts)) + " distinct")
    for code, n in counts.head(40).items():
        mark = "  <- covered" if code in LEAGUE_MAP else ""
        print("    " + code + ": " + str(n) + " fixtures" + mark)


def build_fixture_table(raw_df, known_teams=None):
    if raw_df is None or len(raw_df) == 0:
        return pd.DataFrame()

    div_c  = find(raw_df, ["Div", "League"])
    home_c = find(raw_df, ["HomeTeam", "Home"])
    away_c = find(raw_df, ["AwayTeam", "Away"])
    date_c = find(raw_df, ["Date"])
    time_c = find(raw_df, ["Time"])

    out = pd.DataFrame()
    out["div"]       = raw_df[div_c].astype(str).str.strip()
    out["home_team"] = raw_df[home_c].astype(str).str.strip()
    out["away_team"] = raw_df[away_c].astype(str).str.strip()
    out["date"]      = pd.to_datetime(raw_df[date_c], dayfirst=True, errors="coerce")
    out["time"]      = raw_df[time_c].fillna("").astype(str) if time_c else ""

    out = out[out["div"].isin(LEAGUE_MAP)].copy()
    out["league"] = out["div"].map(LEAGUE_MAP)
    out = out.dropna(subset=["date"])

    # --- supplement with Sofascore / FotMob (NOR + SWZ)
    try:
        extra = fetch_extra_fixtures(days_ahead=14, known_teams=known_teams)
        if len(extra) > 0:
            print("  supplementary source: " + str(len(extra)) + " fixtures")
            for lg in sorted(extra["league"].unique()):
                print("    " + lg + ": " + str((extra["league"] == lg).sum()))
            out = pd.concat([out, extra], ignore_index=True)
    except Exception as e:
        print("  supplementary fetch failed: " + type(e).__name__ + ": " + str(e))

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"])
    out = out.drop_duplicates(
        subset=["league", "date", "home_team", "away_team"]
    ).sort_values(["league", "date"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------- predict
def predict_one(model, row):
    home, away = row["home_team"], row["away_team"]
    m = model.predict_score_matrix(home, away)
    k = m.shape[0]
    xs = np.arange(k)
    ex = float((m.sum(axis=1) * xs).sum())
    ey = float((m.sum(axis=0) * xs).sum())
    unseen = [t for t in (home, away) if t not in model.teams_]

    return {
        "league":    row["league"],
        "div":       row["div"],
        "date":      row["date"].date().isoformat(),
        "time":      row["time"] or None,
        "home_team": home,
        "away_team": away,
        "unseen_teams": unseen,
        "expected_goals": {"home": round(ex, 3), "away": round(ey, 3)},
        "match_probs": {
            "home": round(float(np.tril(m, -1).sum()), 4),
            "draw": round(float(np.trace(m)), 4),
            "away": round(float(np.triu(m, 1).sum()), 4),
        },
        "over_25": round(over_prob(m), 4),
        "btts":    round(btts_prob(m), 4),
        "top_scorelines": [
            {"score": s, "prob": round(p, 4)}
            for s, p in top_scorelines(m, TOP_N_SCORELINES)
        ],
    }


# ---------------------------------------------------------------- output
def write_txt(predictions, meta, path):
    lines = []
    lines.append("=" * 72)
    lines.append("Fixture predictions -- " + meta["generated_at"])
    lines.append("Model: Dixon-Coles, half_life=" + str(meta["half_life_days"]) + "d, "
                 + "trained on " + str(meta["n_train"]) + " matches, "
                 + str(meta["n_teams"]) + " teams")
    lines.append("Leagues: " + ", ".join(meta["leagues"]))
    lines.append("=" * 72)

    current_league = None
    for p in predictions:
        if p["league"] != current_league:
            current_league = p["league"]
            lines.append("")
            lines.append("--- " + current_league + " " + "-" * max(1, 60 - len(current_league)))

        t = (" " + p["time"]) if p["time"] else ""
        lines.append("")
        lines.append(p["date"] + t + "  " + p["home_team"] + " vs " + p["away_team"])
        if p["unseen_teams"]:
            lines.append("  [!] unseen teams (neutral rating): " + ", ".join(p["unseen_teams"]))

        eg = p["expected_goals"]; mp = p["match_probs"]
        lines.append("  Expected goals:  " + p["home_team"] + " " + f"{eg['home']:.2f}" +
                     "  --  " + p["away_team"] + " " + f"{eg['away']:.2f}")
        lines.append("  Match:           home " + f"{mp['home']*100:.1f}%" +
                     "   draw " + f"{mp['draw']*100:.1f}%" +
                     "   away " + f"{mp['away']*100:.1f}%")
        lines.append("  Over 2.5:        " + f"{p['over_25']*100:.1f}%" +
                     "     BTTS: " + f"{p['btts']*100:.1f}%")
        line = "  Most likely:     "
        for s in p["top_scorelines"]:
            line += s["score"] + " (" + f"{s['prob']*100:.1f}%" + ")   "
        lines.append(line.rstrip())

    lines.append("")
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main
def main():
    print("Loading training data...")
    train = load_data()
    print("  " + str(len(train)) + " matches, leagues: " + str(sorted(train["league"].unique())))

    print("Model:")
    model = load_or_fit_model(train)

    print("Fetching fixtures...")
    raw_df, src = fetch_fixtures_raw()
    print("  source: " + src)
    if raw_df is None:
        print("No fixtures data available (fetch failed and no cache).")
        return

    print()
    print("Raw source coverage:")
    diagnose(raw_df)
    print()

    fixtures = build_fixture_table(raw_df, known_teams=model.teams_)
    if len(fixtures) == 0:
        print("No fixtures found for N1 / NOR / SWZ after filtering.")
        return

    print("Predicted leagues: " + str(len(fixtures)) + " fixtures, " +
          str(fixtures["league"].nunique()) + " league(s)")
    for lg in sorted(fixtures["league"].unique()):
        print("  " + lg + ": " + str((fixtures["league"] == lg).sum()))

    print()
    print("Predicting...")
    predictions = [predict_one(model, r) for _, r in fixtures.iterrows()]

    meta = {
        "generated_at":   datetime.now().isoformat(timespec="seconds"),
        "half_life_days": HALF_LIFE_DAYS,
        "n_train":        int(len(train)),
        "n_teams":        int(len(model.teams_)),
        "n_fixtures":     int(len(predictions)),
        "leagues":        sorted(fixtures["league"].unique().tolist()),
        "source":         src,
    }

    json_path = PROCESSED / "prediction_logs.json"
    txt_path  = PROCESSED / "prediction_logs.txt"
    json_path.write_text(json.dumps({"meta": meta, "predictions": predictions}, indent=2))
    write_txt(predictions, meta, txt_path)

    print()
    print("Wrote " + str(json_path))
    print("Wrote " + str(txt_path))


if __name__ == "__main__":
    main()
