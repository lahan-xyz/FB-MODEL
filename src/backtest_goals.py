"""
Walk-forward evaluation of GOAL predictions.

For each league and each test year Y:
  - Train DixonColes on all matches before Jan 1 of Y
  - Predict E[home_goals], E[away_goals] for every match in Y
  - Compare against baselines: league-average and 5-match trailing avg
  - Report RMSE, MAE, and mean Poisson log-likelihood of actual score.

Outputs: src/data/processed/backtest_goals.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

from dixon_coles import DixonColes

DATA = Path(__file__).parent / "data"
PROCESSED = DATA / "processed"
TEST_YEARS = (2023, 2024, 2025)
TRAIL_K = 5

_ALIASES = {
    "home_team":  ["home_team", "HomeTeam", "Home"],
    "away_team":  ["away_team", "AwayTeam", "Away"],
    "home_goals": ["home_goals", "FTHG", "HG"],
    "away_goals": ["away_goals", "FTAG", "AG"],
    "date":       ["date", "Date"],
    "league":     ["league", "League", "Div"],
}


def _canonicalize(df):
    for target, opts in _ALIASES.items():
        if target in df.columns:
            continue
        for o in opts:
            if o in df.columns:
                df = df.rename(columns={o: target})
                break
    return df


def load_data():
    candidates = [PROCESSED / "features.csv", PROCESSED / "matches.csv"]
    for path in candidates:
        if path.exists():
            print("[load_data] using " + str(path))
            df = pd.read_csv(path)
            df = _canonicalize(df)
            df["date"] = pd.to_datetime(df["date"])
            return df.sort_values("date").reset_index(drop=True)
    raise FileNotFoundError("No usable CSV under data/processed/")


def trailing_avg_goals(train_df, team, k=TRAIL_K):
    mask = (train_df["home_team"] == team) | (train_df["away_team"] == team)
    sub = train_df[mask].sort_values("date").tail(k)
    if len(sub) == 0:
        return None
    scored = np.where(sub["home_team"].values == team,
                      sub["home_goals"].values,
                      sub["away_goals"].values)
    return float(scored.mean())


def _metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    return rmse, mae


def evaluate_league_year(league, train, test):
    if len(train) < 50 or len(test) == 0:
        return None

    model = DixonColes().fit(train)

    ex_h, ex_a, lam_h, lam_a, ll_dc = [], [], [], [], []
    for _, r in test.iterrows():
        lam, mu = model._rate(r["home_team"], r["away_team"])
        e_x, e_y = model.predict_goals(r["home_team"], r["away_team"])
        lam_h.append(lam)
        lam_a.append(mu)
        ex_h.append(e_x)
        ex_a.append(e_y)
        ll_dc.append(model.log_prob_score(r["home_team"], r["away_team"],
                                          r["home_goals"], r["away_goals"]))

    yh = test["home_goals"].astype(float).values
    ya = test["away_goals"].astype(float).values

    league_h = float(train["home_goals"].mean())
    league_a = float(train["away_goals"].mean())
    base_h = np.full(len(test), league_h)
    base_a = np.full(len(test), league_a)

    trail_h, trail_a = [], []
    for _, r in test.iterrows():
        th = trailing_avg_goals(train, r["home_team"])
        ta = trailing_avg_goals(train, r["away_team"])
        trail_h.append(th if th is not None else league_h)
        trail_a.append(ta if ta is not None else league_a)

    out = {"league": league, "year": int(test["date"].dt.year.iloc[0]),
           "n_train": int(len(train)), "n_test": int(len(test))}

    for tag, ph, pa in [
        ("dc_lam",     lam_h,   lam_a),
        ("dc_ex",      ex_h,    ex_a),
        ("base_avg",   base_h,  base_a),
        ("base_trail", trail_h, trail_a),
    ]:
        rmse_h, mae_h = _metrics(yh, ph)
        rmse_a, mae_a = _metrics(ya, pa)
        out[tag + "_rmse_h"] = rmse_h
        out[tag + "_rmse_a"] = rmse_a
        out[tag + "_mae_h"]  = mae_h
        out[tag + "_mae_a"]  = mae_a

    out["dc_poisson_ll"] = float(np.mean(ll_dc))
    return out


def main():
    df = load_data()
    print("Loaded " + str(len(df)) + " matches, leagues: " + str(sorted(df["league"].unique())))

    rows = []
    for league, ldf in df.groupby("league"):
        ldf = ldf.sort_values("date")
        for year in TEST_YEARS:
            train = ldf[ldf["date"].dt.year < year]
            test  = ldf[ldf["date"].dt.year == year]
            r = evaluate_league_year(league, train, test)
            if r:
                rows.append(r)

    results = pd.DataFrame(rows)
    out_path = PROCESSED / "backtest_goals.csv"
    results.to_csv(out_path, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 40)
    print()
    print("=== Goal-prediction backtest (walk-forward) ===")
    print(results.round(3).to_string(index=False))
    print()
    print("Saved -> " + str(out_path))


if __name__ == "__main__":
    main()
