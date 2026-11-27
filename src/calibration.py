"""
Goal-prediction calibration.

For each (league, year) walk-forward split, we pool every predicted
(E[X], E[Y]) and the actual (FTHG, FTAG), then:
  - bin predictions into deciles
  - compare mean(pred) vs mean(actual) per bin (calibration curve)
  - report bias (mean residual) and spread

A well-calibrated model has mean(actual) ~ mean(pred) in every bin.

Outputs: data/processed/calibration_goals.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

from backtest_goals import load_data, TEST_YEARS
from dixon_coles import DixonColes

PROCESSED = Path(__file__).parent / "data" / "processed"
N_BINS = 10


def collect(df):
    """Pool (pred, actual) for every test match across all splits."""
    rows = []
    for league, ldf in df.groupby("league"):
        ldf = ldf.sort_values("date")
        for year in TEST_YEARS:
            train = ldf[ldf["date"].dt.year < year]
            test  = ldf[ldf["date"].dt.year == year]
            if len(train) < 50 or len(test) == 0:
                continue
            model = DixonColes().fit(train)
            for _, r in test.iterrows():
                ex, ey = model.predict_goals(r["home_team"], r["away_team"])
                rows.append({
                    "league": league, "year": year,
                    "pred_h": ex, "pred_a": ey,
                    "act_h": r["home_goals"], "act_a": r["away_goals"],
                })
    return pd.DataFrame(rows)


def calibrate_one(col_pred, col_act, label):
    p = col_pred.values
    a = col_act.values
    resid = a - p
    bias = float(np.mean(resid))
    spread = float(np.std(resid))
    # equal-count bins on predicted value
    order = np.argsort(p)
    chunks = np.array_split(order, N_BINS)
    rows = []
    for i, idx in enumerate(chunks):
        if len(idx) == 0:
            continue
        rows.append({
            "target": label,
            "bin": i,
            "n": len(idx),
            "pred_min": float(p[idx].min()),
            "pred_max": float(p[idx].max()),
            "pred_mean": float(p[idx].mean()),
            "act_mean": float(a[idx].mean()),
            "gap": float(a[idx].mean() - p[idx].mean()),
        })
    return pd.DataFrame(rows), {"target": label, "bias": bias, "spread": spread,
                                "n": len(p)}


def main():
    df = load_data()
    pooled = collect(df)
    print("Pooled " + str(len(pooled)) + " test predictions")

    frames, summaries = [], []
    for col_pred, col_act, label in [
        ("pred_h", "act_h", "home_goals"),
        ("pred_a", "act_a", "away_goals"),
    ]:
        binned, summary = calibrate_one(pooled[col_pred], pooled[col_act], label)
        frames.append(binned)
        summaries.append(summary)

    binned_all = pd.concat(frames, ignore_index=True)
    summary_df = pd.DataFrame(summaries)

    out_bins = PROCESSED / "calibration_goals.csv"
    out_sum  = PROCESSED / "calibration_summary.csv"
    binned_all.to_csv(out_bins, index=False)
    summary_df.to_csv(out_sum, index=False)

    pd.set_option("display.width", 160)
    print()
    print("=== Overall bias / spread (actual - predicted) ===")
    print(summary_df.round(3).to_string(index=False))
    print()
    print("=== Calibration curve (deciles) ===")
    print(binned_all.round(3).to_string(index=False))
    print()
    print("Saved -> " + str(out_bins))
    print("Saved -> " + str(out_sum))


if __name__ == "__main__":
    main()
