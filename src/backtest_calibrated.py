"""
Head-to-head: DC-raw vs DC+GLM(stacked on features), walk-forward.

Reports RMSE / MAE per target, Poisson LL of the actual score under each
model's corrected score matrix, and a calibration curve for the stacked
model. Also emits delta vs baseline for decision-making.

Outputs: data/processed/backtest_calibrated.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

from backtest_goals import load_data, TEST_YEARS, _canonicalize
from dixon_coles import DixonColes
from calibrated_model import CalibratedDCModel

PROCESSED = Path(__file__).parent / "data" / "processed"

# Feature set: pure-model features only. No mkt_p_*.
# Edit here once we confirm the actual column names in features.csv.
FEATURE_COLS = [
    "elo_diff", "elo_diff_hfa",
    "h_form5",  "a_form5",
    "h_form10", "a_form10",
    "h_gf5", "h_ga5", "a_gf5", "a_ga5",
    "h_rest", "a_rest",
]


def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def _mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def eval_split(league, year, train, test, feat_cols):
    if len(train) < 100 or len(test) == 0:
        return None

    base = DixonColes().fit(train)
    cal  = CalibratedDCModel(feat_cols, l2=1.0, n_folds=3).fit(train)

    yh = test["home_goals"].astype(float).values
    ya = test["away_goals"].astype(float).values

    base_ph, base_pa, base_ll = [], [], []
    cal_ph,  cal_pa,  cal_ll  = [], [], []

    for _, r in test.iterrows():
        # baseline
        bm = base.predict_score_matrix(r["home_team"], r["away_team"])
        base_ph.append(float((bm.sum(axis=1) * np.arange(bm.shape[0])).sum()))
        base_pa.append(float((bm.sum(axis=0) * np.arange(bm.shape[0])).sum()))
        base_ll.append(np.log(max(bm[int(r["home_goals"]), int(r["away_goals"])], 1e-12)))

        # calibrated
        out = cal.predict_match(r)
        cal_ph.append(out["ex_h"])
        cal_pa.append(out["ex_a"])
        m = out["matrix"]
        cal_ll.append(np.log(max(m[int(r["home_goals"]), int(r["away_goals"])], 1e-12)))

    return {
        "league": league, "year": year,
        "n_train": len(train), "n_test": len(test),
        "base_rmse_h": _rmse(yh, base_ph), "base_rmse_a": _rmse(ya, base_pa),
        "base_mae_h":  _mae(yh, base_ph),  "base_mae_a":  _mae(ya, base_pa),
        "cal_rmse_h":  _rmse(yh, cal_ph),  "cal_rmse_a":  _rmse(ya, cal_pa),
        "cal_mae_h":   _mae(yh, cal_ph),   "cal_mae_a":   _mae(ya, cal_pa),
        "base_poisson_ll": float(np.mean(base_ll)),
        "cal_poisson_ll":  float(np.mean(cal_ll)),
    }


def main():
    df = load_data()

    # Validate feature columns
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print("MISSING feature columns: " + str(missing))
        print("Available columns: " + str(list(df.columns)))
        raise SystemExit(1)

    rows = []
    for league, ldf in df.groupby("league"):
        ldf = ldf.sort_values("date")
        for year in TEST_YEARS:
            train = ldf[ldf["date"].dt.year < year]
            test  = ldf[ldf["date"].dt.year == year]
            r = eval_split(league, year, train, test, FEATURE_COLS)
            if r:
                rows.append(r)

    res = pd.DataFrame(rows)
    out = PROCESSED / "backtest_calibrated.csv"
    res.to_csv(out, index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print()
    print("=== DC-raw vs DC+GLM(features), walk-forward ===")
    print(res.round(3).to_string(index=False))

    # Aggregate
    print()
    print("=== Aggregates across all league-years ===")
    agg = res[["base_rmse_h", "base_rmse_a", "cal_rmse_h", "cal_rmse_a",
               "base_mae_h", "base_mae_a", "cal_mae_h", "cal_mae_a",
               "base_poisson_ll", "cal_poisson_ll"]].mean()
    print(agg.round(4).to_string())
    print()
    print("Saved -> " + str(out))


if __name__ == "__main__":
    main()
