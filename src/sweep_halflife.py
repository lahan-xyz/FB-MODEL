"""
Does relaxing the time-decay half-life improve O/U 2.5 performance?

Compelling test of "data-starvation" hypothesis: if 730/1460 wins on
log-loss over 365, then backfilling Eredivisie history is worth doing.
If 365 wins, more history won't help; pivot instead.

Same walk-forward protocol. 9 fits (3 years x 3 leagues), but only
Eredivisie has O/U odds -- so 3 test fits x 5 half-lives = 15 DC fits.

Outputs: data/processed/sweep_halflife.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

from backtest_markets import (load_all, over_prob_from_matrix, market_p_over,
                              logloss, brier, TEST_YEARS)
from dixon_coles import DixonColes

DATA = Path(__file__).parent / "data" / "processed"
HALF_LIVES = (180, 365, 730, 1460, 2920)


def predict_split(train, test, half_life):
    model = DixonColes(half_life_days=half_life).fit(train)
    pm, pk, y = [], [], []
    for _, r in test.iterrows():
        m = model.predict_score_matrix(r["home_team"], r["away_team"])
        pm.append(over_prob_from_matrix(m))
        p_o, _ = market_p_over(r["over25_odds"], r["under25_odds"])
        pk.append(p_o)
        y.append(1 if (r["home_goals"] + r["away_goals"]) >= 3 else 0)
    return np.array(pm), np.array(pk), np.array(y)


def main():
    df = load_all()
    rows = []
    for league, ldf in df.groupby("league"):
        ldf = ldf.sort_values("date")
        for year in TEST_YEARS:
            train = ldf[ldf["date"].dt.year < year]
            test  = ldf[ldf["date"].dt.year == year]
            if len(train) < 100 or len(test) == 0:
                continue
            for hl in HALF_LIVES:
                pm, pk, y = predict_split(train, test, hl)
                rows.append({
                    "league": league, "year": year, "half_life": hl,
                    "n_test": len(test),
                    "ll_model":  logloss(pm, y),
                    "ll_market": logloss(pk, y),
                    "brier_model": brier(pm, y),
                    "over_rate": float(y.mean()),
                })
                print(f"  {league} {year} hl={hl}  ll_model={rows[-1]['ll_model']:.4f}  ll_market={rows[-1]['ll_market']:.4f}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(DATA / "sweep_halflife.csv", index=False)

    pd.set_option("display.width", 220)
    print()
    print("=== Per league-year x half-life ===")
    print(res.round(4).to_string(index=False))
    print()
    print("=== Mean across splits by half-life ===")
    agg = (res.assign(delta=res["ll_model"] - res["ll_market"])
              .groupby("half_life")
              .agg(ll_model=("ll_model","mean"),
                   ll_market=("ll_market","mean"),
                   delta=("delta","mean"),
                   brier=("brier_model","mean")))
    print(agg.round(4).to_string())
    print()
    print("=== Per-year view: does longer half-life help 2023 more than 2025? ===")
    piv = res.pivot_table(index=["year"], columns="half_life", values="ll_model")
    print(piv.round(4).to_string())
    print()
    print("Saved -> " + str(DATA / "sweep_halflife.csv"))


if __name__ == "__main__":
    main()
