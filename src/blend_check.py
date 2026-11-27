"""
Is there any model edge on O/U 2.5, and does it grow with training size?

For each league-year split:
  - Fit DC on train
  - For each w in WS, tune p_blend on TRAIN via log-loss (learned w*)
  - Evaluate on TEST with w* and with fixed w (for the monotone check)
  - Report log-loss(model), log-loss(market), log-loss(blend at w*)
  - Also report calibration curve of raw model on test (tail overconfidence?)

Outputs: data/processed/blend_check.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from backtest_markets import (load_all, over_prob_from_matrix, market_p_over,
                              logloss, TEST_YEARS)
from dixon_coles import DixonColes

DATA = Path(__file__).parent / "data" / "processed"
WS = np.linspace(0.0, 1.0, 21)


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def blend(p_model, p_market, w):
    return sigmoid(w * logit(p_model) + (1 - w) * logit(p_market))


def predict_split(train, test):
    model = DixonColes().fit(train)
    pm, pk, y = [], [], []
    for _, r in test.iterrows():
        m = model.predict_score_matrix(r["home_team"], r["away_team"])
        p_m = over_prob_from_matrix(m)
        p_o, _ = market_p_over(r["over25_odds"], r["under25_odds"])
        y.append(1 if (r["home_goals"] + r["away_goals"]) >= 3 else 0)
        pm.append(p_m); pk.append(p_o)
    return np.array(pm), np.array(pk), np.array(y)


def fit_w_on_train(train):
    """Return w* minimizing train log-loss of the blend."""
    pm, pk, y = predict_split(train, train)
    def obj(w):
        return logloss(blend(pm, pk, w), y)
    res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded")
    return float(res.x), obj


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

            w_star, _ = fit_w_on_train(train)
            pm, pk, y = predict_split(train, test)

            out = {
                "league": league, "year": year, "n_train": len(train), "n_test": len(test),
                "w_star": w_star,
                "ll_model":  logloss(pm, y),
                "ll_market": logloss(pk, y),
            }
            for w in (0.0, 0.10, 0.25, 0.50):
                out["ll_w" + f"{w:.2f}"] = logloss(blend(pm, pk, w), y)
            out["ll_blend_wstar"] = logloss(blend(pm, pk, w_star), y)
            rows.append(out)

    res = pd.DataFrame(rows)
    res.to_csv(DATA / "blend_check.csv", index=False)

    pd.set_option("display.width", 220)
    print("=== Per league-year: fitted w*, and log-loss under w grid ===")
    print(res.round(4).to_string(index=False))
    print()
    print("=== Aggregates ===")
    print(res.drop(columns=["league","year"]).mean(numeric_only=True).round(4).to_string())
    print()
    print("w* trend across test years (mean):")
    print(res.groupby("year")["w_star"].mean().round(3).to_string())
    print()
    print("delta ll vs market at each fixed w (negative = model edge):")
    for col in ["ll_w0.00","ll_w0.10","ll_w0.25","ll_w0.50","ll_blend_wstar"]:
        print("  " + col + ": " + f"{(res[col] - res['ll_market']).mean():+.4f}")
    print()
    print("Saved -> " + str(DATA / "blend_check.csv"))


if __name__ == "__main__":
    main()
