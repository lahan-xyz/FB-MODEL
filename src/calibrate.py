"""
Calibration report: join predictions_history.csv with actual results in
matches.csv, compute goal-prediction error and outcome log-loss, show a
rolling trend.

Only predictions whose fixture has since finished can be scored. Unmatched
predictions (future fixtures, postponed games, name mismatches) are skipped
and reported separately.

Usage:
    python calibrate.py                    # all history
    python calibrate.py --days 30          # last 30 days of run_iso
    python calibrate.py --days 30 --verbose
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED = Path(__file__).parent / "data" / "processed"
HIST      = PROCESSED / "predictions_history.csv"
MATCHES   = PROCESSED / "matches.csv"


def outcome_one_hot(hg, ag):
    if hg > ag: return np.array([1.0, 0.0, 0.0])
    if hg < ag: return np.array([0.0, 0.0, 1.0])
    return np.array([0.0, 1.0, 0.0])


def logloss(p, y, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=None,
                    help="limit to predictions from the last N days (by run_iso)")
    ap.add_argument("--verbose", action="store_true",
                    help="print per-match rows with the largest errors")
    args = ap.parse_args()

    if not HIST.exists():
        raise SystemExit("No predictions_history.csv -- run predict_fixtures.py first")
    if not MATCHES.exists():
        raise SystemExit("No matches.csv -- run clean.py first")

    hist = pd.read_csv(HIST, parse_dates=["date", "run_iso"])
    matches = pd.read_csv(MATCHES, parse_dates=["date"])

    # Merge in FotMob-sourced recent results (fresher than football-data's
    # NOR/SWZ feeds). matches.csv wins when both have a fixture; recent
    # fills gaps where football-data hasn't published yet.
    recent_path = PROCESSED / "recent_results.csv"
    if recent_path.exists():
        recent = pd.read_csv(recent_path, parse_dates=["date"])
        recent = recent[["league", "date", "home_team", "away_team",
                         "home_goals", "away_goals"]].copy()
        before = len(matches)
        matches = pd.concat(
            [matches[["league", "date", "home_team", "away_team",
                      "home_goals", "away_goals"]], recent],
            ignore_index=True,
        )
        matches = matches.dropna(subset=["home_goals", "away_goals"])
        matches = matches.drop_duplicates(
            subset=["league", "date", "home_team", "away_team"], keep="first"
        ).reset_index(drop=True)
        print(f"Results sources: matches.csv {before} + recent_results.csv "
              f"{len(recent)} -> {len(matches)} unique")

    # Only score predictions whose kickoff was AFTER the prediction was made.
    # Predictions for already-played matches aren't forecasts -- skip them.
    kickoff = hist["date"].copy()
    has_time = hist["time"].notna() & (hist["time"].astype(str) != "")
    if has_time.any():
        kickoff = kickoff.where(~has_time,
                                hist["date"] + pd.to_timedelta(
                                    hist["time"].astype(str) + ":00",
                                    errors="coerce"))
    hist = hist[hist["run_iso"] < kickoff].copy()
    print(f"Forecast predictions only: {len(hist)} of {len(hist) + (~has_time).sum()} total")

    if args.days is not None:
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=args.days)
        hist = hist[hist["run_iso"] >= cutoff]

    key = ["league", "date", "home_team", "away_team"]
    cols = key + ["home_goals", "away_goals"]
    joined = hist.merge(matches[cols], on=key, how="left", indicator=True)

    matched = joined[joined["_merge"] == "both"].copy()
    unmatched = joined[joined["_merge"] == "left_only"]
    n_total = len(joined)
    n_matched = len(matched)

    if n_matched == 0:
        print(f"Predictions in history: {n_total}")
        print("No matched results yet -- results not yet available in matches.csv")
        print("Run: python fetch_data.py && python clean.py && python features.py")
        return

    yh = matched["home_goals"].astype(float).values
    ya = matched["away_goals"].astype(float).values
    eh = matched["ex_h"].astype(float).values
    ea = matched["ex_a"].astype(float).values

    rmse_h = float(np.sqrt(np.mean((yh - eh) ** 2)))
    rmse_a = float(np.sqrt(np.mean((ya - ea) ** 2)))
    mae_h  = float(np.mean(np.abs(yh - eh)))
    mae_a  = float(np.mean(np.abs(ya - ea)))

    ph = matched["p_home"].astype(float).values
    pd_ = matched["p_draw"].astype(float).values
    pa = matched["p_away"].astype(float).values
    P = np.stack([ph, pd_, pa], axis=1)
    Y = np.stack([outcome_one_hot(int(h), int(a)) for h, a in zip(yh, ya)], axis=0)
    outcome_ll = float(-(Y * np.log(np.clip(P, 1e-12, 1))).sum(axis=1).mean())

    over_actual = ((yh + ya) >= 3).astype(int)
    over_pred = matched["over_25"].astype(float).values
    over_ll = logloss(over_pred, over_actual)
    over_hit = float((over_pred.round() == over_actual).mean())

    # calibration decile for Over 2.5
    matched["over_pred_bin"] = pd.cut(over_pred, bins=np.linspace(0, 1, 11),
                                       include_lowest=True)
    calib = (matched.groupby("over_pred_bin", observed=True)
             .agg(n=("over_actual", lambda s: len(s)),
                  p_pred=("over_25", "mean"),
                  p_actual=("over_actual", "mean")) if False else None)

    # simpler: rebuild over_actual column then group
    matched["over_actual"] = over_actual
    calib = (matched.groupby("over_pred_bin", observed=True)
             .agg(n=("over_actual", "size"),
                  p_pred=("over_25", "mean"),
                  p_actual=("over_actual", "mean"))
             .reset_index())
    calib["gap"] = calib["p_actual"] - calib["p_pred"]

    print("=" * 64)
    print("Calibration report")
    print("=" * 64)
    if n_matched < 15:
        print()
        print(f"  [!] Only {n_matched} matched prediction(s) -- every metric below")
        print("      is noise-dominated. Interpretable signal starts around n=30.")
        print("      Wait for more fixtures to complete before drawing conclusions.")
    print(f"  history rows:       {n_total}")
    print(f"  matched to results: {n_matched}")
    print(f"  awaiting result:    {len(unmatched)}")
    print()
    # Single-match outlier check -- one blowout can dominate a small sample
    per_match_sq = (yh - eh) ** 2 + (ya - ea) ** 2
    if len(per_match_sq) >= 3:
        total_sq = per_match_sq.sum()
        top_idx = per_match_sq.argmax()
        top_share = per_match_sq[top_idx] / total_sq if total_sq > 0 else 0
        if top_share > 0.5:
            m = matched.iloc[top_idx]
            print(f"  [!] Outlier: {m['home_team']} {int(m['home_goals'])}-"
                  f"{int(m['away_goals'])} {m['away_team']} "
                  f"(pred {m['ex_h']:.2f}/{m['ex_a']:.2f}) "
                  f"accounts for {top_share*100:.0f}% of total error")
            print(f"      RMSE excluding this match: "
                  f"{np.sqrt((total_sq - per_match_sq[top_idx]) / max(1, len(per_match_sq)-1)):.3f}")
            print()

    print("Goal prediction:")
    print(f"  Home RMSE  {rmse_h:.3f}    MAE {mae_h:.3f}")
    print(f"  Away RMSE  {rmse_a:.3f}    MAE {mae_a:.3f}")
    print()
    print("Outcome (H/D/A):")
    print(f"  log-loss   {outcome_ll:.4f}   (uniform baseline = 1.0986)")
    print()
    print("Over 2.5:")
    print(f"  log-loss   {over_ll:.4f}")
    print(f"  hit rate   {over_hit:.3f}   (majority baseline = {max(over_actual.mean(), 1-over_actual.mean()):.3f})")
    print()
    print("Over 2.5 calibration (deciles):")
    print(calib.round(3).to_string(index=False))

    if "run_iso" in matched.columns:
        matched["week"] = matched["run_iso"].dt.to_period("W").astype(str)
        weekly = (matched.groupby("week")
                  .agg(n=("ex_h", "size"),
                       rmse_h=("ex_h", lambda s: np.nan),
                       )
                  if False else None)
        # rebuild properly
        def wm_rmse(s): return np.nan
        wrows = []
        for wk, g in matched.groupby("week"):
            yh_ = g["home_goals"].astype(float)
            ya_ = g["away_goals"].astype(float)
            eh_ = g["ex_h"].astype(float)
            ea_ = g["ex_a"].astype(float)
            wrows.append({
                "week": wk,
                "n": len(g),
                "rmse_h": np.sqrt(np.mean((yh_ - eh_) ** 2)),
                "rmse_a": np.sqrt(np.mean((ya_ - ea_) ** 2)),
            })
        wdf = pd.DataFrame(wrows)
        print()
        print("Per run-week trend:")
        print(wdf.round(3).to_string(index=False))

    if args.verbose:
        err = ((yh - eh) ** 2 + (ya - ea) ** 2) ** 0.5
        matched["err"] = err
        worst = matched.nlargest(10, "err")[["date","home_team","away_team","ex_h","ex_a","home_goals","away_goals","err"]]
        print()
        print("Largest errors:")
        print(worst.round(2).to_string(index=False))

    # Machine-readable summary
    summary_path = PROCESSED / "calibration_summary.json"
    summary = {
        "report_time": pd.Timestamp.now().isoformat(timespec="seconds"),
        "n_history": int(n_total),
        "n_matched": int(n_matched),
        "n_pending": int(len(unmatched)),
        "rmse_home": rmse_h,
        "rmse_away": rmse_a,
        "mae_home": mae_h,
        "mae_away": mae_a,
        "outcome_logloss": outcome_ll,
        "over25_logloss": over_ll,
        "over25_hit": over_hit,
    }
    import json
    summary_path.write_text(json.dumps(summary, indent=2))
    print()
    print("Saved -> " + str(summary_path))


if __name__ == "__main__":
    main()
