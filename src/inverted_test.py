"""
Test: does betting AGAINST the model's most-confident O/U call make money?

For each test match:
  - compute p_model(Over 2.5) from the score matrix
  - if p_model >= hi: bet UNDER (the model is 'sure' Over -> go opposite)
  - if p_model <= lo: bet OVER
  - else: no bet
Sweep hi in {0.60..0.80}, lo in {0.20..0.40}.

Also: a 'passive bias' test -- bet UNDER on every test match when the
model P(Over) > 0.5 (no market EV filter). This isolates whether the
market itself is mispriced toward Over.

Outputs: data/processed/inverted_test.csv, data/processed/passive_under.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

from backtest_markets import (load_all, over_prob_from_matrix, market_p_over,
                              TEST_YEARS)
from dixon_coles import DixonColes

DATA = Path(__file__).parent / "data" / "processed"
HI_GRID = (0.60, 0.65, 0.70, 0.75, 0.80)
LO_GRID = (0.20, 0.25, 0.30, 0.35, 0.40)


def predict(test_row, model):
    m = model.predict_score_matrix(test_row["home_team"], test_row["away_team"])
    return over_prob_from_matrix(m)


def main():
    df = load_all()
    all_rows = []
    passive_rows = []

    for league, ldf in df.groupby("league"):
        ldf = ldf.sort_values("date")
        for year in TEST_YEARS:
            train = ldf[ldf["date"].dt.year < year]
            test  = ldf[ldf["date"].dt.year == year]
            if len(train) < 100 or len(test) == 0:
                continue
            model = DixonColes().fit(train)

            pm = np.array([predict(r, model) for _, r in test.iterrows()])
            ov = test["over25_odds"].astype(float).values
            un = test["under25_odds"].astype(float).values
            act_over = ((test["home_goals"] + test["away_goals"]) >= 3).astype(int).values

            # --- inverted strategy at each (hi, lo) threshold combo
            for hi in HI_GRID:
                for lo in LO_GRID:
                    bets = []
                    for i in range(len(pm)):
                        if pm[i] >= hi:      # model says Over -> bet Under
                            won = 1 - act_over[i]
                            pnl = (un[i] - 1.0) if won else -1.0
                            bets.append(("under", won, pnl, pm[i]))
                        elif pm[i] <= lo:    # model says Under -> bet Over
                            won = act_over[i]
                            pnl = (ov[i] - 1.0) if won else -1.0
                            bets.append(("over", won, pnl, pm[i]))
                    if not bets:
                        continue
                    bdf = pd.DataFrame(bets, columns=["side","won","pnl","p_model"])
                    all_rows.append({
                        "league": league, "year": year, "hi": hi, "lo": lo,
                        "n": len(bdf),
                        "roi": float(bdf["pnl"].mean()),
                        "hit": float(bdf["won"].mean()),
                    })

            # --- passive under: bet Under on matches where model P(Over) > 0.5
            mask = pm > 0.5
            if mask.any():
                won = (1 - act_over[mask])
                pnl = np.where(won == 1, un[mask] - 1.0, -1.0)
                passive_rows.append({
                    "league": league, "year": year, "n": int(mask.sum()),
                    "roi": float(pnl.mean()),
                    "hit": float(won.mean()),
                })

    inv = pd.DataFrame(all_rows)
    inv.to_csv(DATA / "inverted_test.csv", index=False)
    pas = pd.DataFrame(passive_rows)
    pas.to_csv(DATA / "passive_under.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)

    print("=== Inverted strategy: aggregate ROI per (hi, lo) ===")
    pivot = inv.groupby(["hi","lo"]).agg(
        n=("n","sum"),
        roi=("roi", lambda s: np.nan),
    ).reset_index()
    # weighted avg needs raw aggregation
    agg = (inv.assign(pnl_w=inv["roi"] * inv["n"])
              .groupby(["hi","lo"])
              .agg(n=("n","sum"), pnl=("pnl_w","sum"))
              .reset_index())
    agg["roi"] = agg["pnl"] / agg["n"]
    print(agg.drop(columns=["pnl"]).round(4).to_string(index=False))
    print()
    print("=== Best (hi, lo) by ROI (with n >= 50) ===")
    good = agg[agg["n"] >= 50].sort_values("roi", ascending=False).head(5)
    print(good.drop(columns=["pnl"]).round(4).to_string(index=False))
    print()
    print("=== Passive Under (model P(Over)>0.5, bet Under, no filter) ===")
    if len(pas):
        print(pas.round(4).to_string(index=False))
        print("overall ROI: " + f"{pas['roi'].mean():+.4f}" +
              "  across n=" + str(pas['n'].sum()) + " bets")
    print()
    print("Saved -> inverted_test.csv, passive_under.csv")


if __name__ == "__main__":
    main()
