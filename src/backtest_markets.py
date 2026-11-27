"""
Walk-forward backtest of Over/Under 2.5 predictions from Dixon-Coles.

For each league-year split:
  - train DC on matches before Jan 1 of test year
  - for each test match, derive P(Over 2.5) from the score matrix
  - compare against market fair P(Over) (de-vigged with the two-way book)
  - metrics: log-loss (model vs market), Brier (model vs market)
  - betting sim: flat 1u on the +EV side at thresholds 3/5/8/10%
  - calibration curve: decile of predicted P(Over) vs actual over rate

Outputs:
  data/processed/backtest_markets.csv   per-split metrics
  data/processed/bets_markets.csv       every simulated bet
  data/processed/calib_over25.csv       pooled decile calibration
"""
from pathlib import Path
import numpy as np
import pandas as pd

from dixon_coles import DixonColes

DATA = Path(__file__).parent / "data" / "processed"
TEST_YEARS = (2023, 2024, 2025)
EV_THRESHOLDS = (0.03, 0.05, 0.08, 0.10)


def over_prob_from_matrix(m):
    k = m.shape[0]
    x = np.arange(k)
    mask = (x[:, None] + x[None, :]) >= 3
    return float(m[mask].sum())


def market_p_over(over_odds, under_odds):
    po = 1.0 / over_odds
    pu = 1.0 / under_odds
    s = po + pu
    return po / s, pu / s


def logloss(p, y, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def load_all():
    feat = pd.read_csv(DATA / "features.csv", parse_dates=["date"])
    mkt  = pd.read_csv(DATA / "markets.csv",  parse_dates=["date"])
    key = ["league", "date", "home_team", "away_team"]
    df = feat.merge(mkt, on=key, how="inner")
    df = df.sort_values(["league", "date"]).reset_index(drop=True)
    return df


def eval_split(league, year, train, test):
    if len(train) < 100 or len(test) == 0:
        return None, []

    model = DixonColes().fit(train)

    y_actual, p_model, p_market, over_odds, under_odds = [], [], [], [], []
    for _, r in test.iterrows():
        m = model.predict_score_matrix(r["home_team"], r["away_team"])
        p_m = over_prob_from_matrix(m)
        p_o, p_u = market_p_over(r["over25_odds"], r["under25_odds"])
        act = 1 if (r["home_goals"] + r["away_goals"]) >= 3 else 0

        y_actual.append(act)
        p_model.append(p_m)
        p_market.append(p_o)
        over_odds.append(float(r["over25_odds"]))
        under_odds.append(float(r["under25_odds"]))

    y_actual = np.array(y_actual)
    p_model  = np.array(p_model)
    p_market = np.array(p_market)
    over_odds  = np.array(over_odds)
    under_odds = np.array(under_odds)

    # --- model's EV for each side, based on its own prob
    ev_over  = p_model       * over_odds  - 1.0
    ev_under = (1 - p_model) * under_odds - 1.0

    bets = []
    for i, (_, r) in enumerate(test.iterrows()):
        # pick the best side if it clears the smallest threshold
        side = None
        ev = max(ev_over[i], ev_under[i])
        if ev_over[i] >= ev_under[i] and ev_over[i] > EV_THRESHOLDS[0]:
            side, odds, p_hit, p_mkt = "over", over_odds[i], p_model[i], p_market[i]
        elif ev_under[i] > EV_THRESHOLDS[0]:
            side, odds, p_hit, p_mkt = "under", under_odds[i], 1 - p_model[i], 1 - p_market[i]
        if side:
            won = int((y_actual[i] == 1) if side == "over" else (y_actual[i] == 0))
            pnl = (odds - 1.0) if won else -1.0
            bets.append({
                "league": league, "year": year, "date": r["date"],
                "home_team": r["home_team"], "away_team": r["away_team"],
                "side": side, "p_model": p_hit, "p_market": p_mkt,
                "odds": odds, "ev": ev, "won": won, "pnl": pnl,
            })

    bets_df = pd.DataFrame(bets)

    out = {
        "league": league, "year": year, "n_test": len(test),
        "logloss_model":  logloss(p_model, y_actual),
        "logloss_market": logloss(p_market, y_actual),
        "brier_model":    brier(p_model, y_actual),
        "brier_market":   brier(p_market, y_actual),
        "over_rate":      float(y_actual.mean()),
    }
    for thr in EV_THRESHOLDS:
        sub = bets_df[bets_df["ev"] >= thr] if len(bets_df) else bets_df
        out["bets_ev" + str(int(thr * 100)).zfill(2)] = int(len(sub))
        out["roi_ev"  + str(int(thr * 100)).zfill(2)] = float(sub["pnl"].mean()) if len(sub) else np.nan

    return out, bets_df


def main():
    df = load_all()
    print("loaded " + str(len(df)) + " matches with O/U odds")

    rows, all_bets = [], []
    for league, ldf in df.groupby("league"):
        ldf = ldf.sort_values("date")
        for year in TEST_YEARS:
            train = ldf[ldf["date"].dt.year < year]
            test  = ldf[ldf["date"].dt.year == year]
            r, bets = eval_split(league, year, train, test)
            if r:
                rows.append(r)
                if len(bets):
                    all_bets.append(bets)

    res = pd.DataFrame(rows)
    res.to_csv(DATA / "backtest_markets.csv", index=False)

    bets_df = pd.concat(all_bets, ignore_index=True) if all_bets else pd.DataFrame()
    bets_df.to_csv(DATA / "bets_markets.csv", index=False)

    # pooled calibration
    if len(bets_df):
        calib = (bets_df.assign(dec=pd.qcut(bets_df["p_model"], 10, labels=False))
                        .groupby("dec")
                        .agg(n=("won","size"),
                             p_pred=("p_model","mean"),
                             p_actual=("won","mean"),
                             gap=("won", lambda s: np.nan))
                        .reset_index())
        calib["gap"] = calib["p_actual"] - calib["p_pred"]
        calib.to_csv(DATA / "calib_over25.csv", index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    print()
    print("=== Per league-year ===")
    print(res.round(4).to_string(index=False))
    print()
    print("=== Aggregates ===")
    print(res.drop(columns=["league","year"]).mean(numeric_only=True).round(4).to_string())
    print()
    print("=== Bets summary (from all splits combined) ===")
    if len(bets_df):
        for thr in EV_THRESHOLDS:
            sub = bets_df[bets_df["ev"] >= thr]
            if len(sub):
                print("EV>=" + str(int(thr*100)) + "%: n=" + str(len(sub)) +
                      "  roi=" + f"{sub['pnl'].mean()*100:.2f}%" +
                      "  hit_rate=" + f"{sub['won'].mean()*100:.1f}%")
            else:
                print("EV>=" + str(int(thr*100)) + "%: n=0")
    print()
    print("Saved -> backtest_markets.csv, bets_markets.csv, calib_over25.csv")


if __name__ == "__main__":
    main()
