"""
Export a fitted DixonColes model to a self-describing JSON file.

The JSON is portable: any language can reproduce predictions in ~30 lines
using only stdlib + a Poisson PMF. The `predictor_pseudocode` field inside
the JSON is the complete recipe -- see predict_from_json.py for a Python
reference implementation.

Usage:
  python export_model.py                           # use cached model -> data/processed/dc_model.json
  python export_model.py --no-cache                # refit, then export
  python export_model.py --snapshot                # also write models/dc_<ts>.json
  python export_model.py --out path/to/model.json  # custom output path

Exit codes:
  0  success
  1  no model available (cache missing and fitting failed)
  2  post-export verification failed
"""
import argparse
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from backtest_goals import load_data
from dixon_coles import DixonColes

DATA      = Path(__file__).resolve().parent / "data"
PROCESSED = DATA / "processed"
MODELS    = Path(__file__).resolve().parent.parent / "models"
CACHE_PKL = PROCESSED / "dc_model.pkl"
CACHE_META = PROCESSED / "dc_model.meta"

FORMAT_VERSION = "1.0"
PRECISION = 6   # decimals in the exported parameters

# Complete recipe for reproducing predictions from this JSON alone.
PREDICTOR_PSEUDOCODE = [
    "1. Parse JSON -> {home_adv, rho, teams: {name: {attack, defense}}}",
    "2. lam = exp(attack[home] + defense[away] + home_adv)",
    "3. mu  = exp(attack[away] + defense[home])",
    "4. P(X=x, Y=y) = poisson_pmf(x, lam) * poisson_pmf(y, mu) * tau(x, y)",
    "5. tau(x,y) = 1 - lam*mu*rho   if (x,y)==(0,0)",
    "             1 + lam*rho      if (x,y)==(0,1)",
    "             1 + mu*rho       if (x,y)==(1,0)",
    "             1 - rho          if (x,y)==(1,1)",
    "             1                otherwise",
    "6. Normalise the score matrix to sum to 1",
    "7. H/D/A = sum lower-triangle / trace / upper-triangle",
    "8. E[home_goals] = sum_x x * P(X=x), E[away_goals] = sum_y y * P(Y=y)",
]


def model_to_dict(model, fitted_at=None):
    teams = {}
    for t, a, d in zip(model.teams_, model.attack_, model.defense_):
        teams[t] = {
            "attack":  round(float(a), PRECISION),
            "defense": round(float(d), PRECISION),
        }
    return {
        "format_version":     FORMAT_VERSION,
        "model_type":         "dixon-coles",
        "fitted_at":          fitted_at or datetime.now().isoformat(timespec="seconds"),
        "n_teams":            len(teams),
        "half_life_days":     float(model.half_life_days),
        "reg":                float(model.reg),
        "home_adv":           round(float(model.home_adv_), PRECISION),
        "rho":                round(float(model.rho_), PRECISION),
        "predictor_pseudocode": PREDICTOR_PSEUDOCODE,
        "teams":              teams,
    }


def _load_or_fit(no_cache):
    """Return (model, fitted_at_iso, source_str)."""
    if not no_cache and CACHE_PKL.exists():
        try:
            with CACHE_PKL.open("rb") as f:
                model = pickle.load(f)
            meta = {}
            if CACHE_META.exists():
                try:
                    meta = json.loads(CACHE_META.read_text())
                except Exception:
                    pass
            return model, meta.get("fitted_at"), "cache"
        except Exception as e:
            print("  cache load failed: " + str(e), file=sys.stderr)

    print("  fitting Dixon-Coles (no valid cache)...")
    train = load_data()
    model = DixonColes().fit(train)
    print("  fitted on " + str(len(train)) + " matches, "
          + str(len(model.teams_)) + " teams")
    return model, None, "fresh fit"


def _verify_roundtrip(model, data):
    """Compute a handful of predictions from both model and JSON; compare."""
    sample_pairs = [("Ajax", "PSV Eindhoven"), ("Molde", "Rosenborg"),
                    ("Basel", "Zurich")]
    from scipy.stats import poisson

    teams = data["teams"]
    max_diff = 0.0
    for home, away in sample_pairs:
        if home not in teams or away not in teams:
            continue
        # from pickle
        m1 = model.predict_score_matrix(home, away)
        # from JSON (reimplement using the pseudocode)
        lam = np.exp(teams[home]["attack"] + teams[away]["defense"] + data["home_adv"])
        mu  = np.exp(teams[away]["attack"] + teams[home]["defense"])
        rho = data["rho"]
        k = m1.shape[0]
        xs = np.arange(k)
        m2 = np.outer(poisson.pmf(xs, lam), poisson.pmf(xs, mu))
        m2[0, 0] *= (1 - lam * mu * rho)
        m2[0, 1] *= (1 + lam * rho)
        m2[1, 0] *= (1 + mu * rho)
        m2[1, 1] *= (1 - rho)
        m2 = np.clip(m2, 0, None)
        m2 /= m2.sum()
        max_diff = max(max_diff, float(np.abs(m1 - m2).max()))
    return max_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true",
                    help="refit before exporting (use after editing dixon_coles.py)")
    ap.add_argument("--snapshot", action="store_true",
                    help="also write models/dc_<timestamp>.json for versioning")
    ap.add_argument("--out", type=Path, default=PROCESSED / "dc_model.json",
                    help="output path (default: data/processed/dc_model.json)")
    args = ap.parse_args()

    print("Loading model...")
    model, fitted_at, source = _load_or_fit(args.no_cache)
    print("  source: " + source + "  (" + str(len(model.teams_)) + " teams)")

    data = model_to_dict(model, fitted_at=fitted_at)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2))
    print("  wrote " + str(args.out) + " (" + str(args.out.stat().st_size) + " bytes)")

    if args.snapshot:
        MODELS.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        snap = MODELS / ("dc_" + ts + ".json")
        snap.write_text(json.dumps(data, indent=2))
        print("  snapshot " + str(snap))

    print("Verifying round-trip...")
    max_diff = _verify_roundtrip(model, data)
    tol = 1e-4
    if max_diff > tol:
        print("  FAIL: max probability diff " + f"{max_diff:.6f}" + " > " + str(tol),
              file=sys.stderr)
        sys.exit(2)
    print("  ok (max prob diff " + f"{max_diff:.2e}" + ")")

    print()
    print("Model summary:")
    print("  teams:          " + str(data["n_teams"]))
    print("  home_adv:       " + str(data["home_adv"]))
    print("  rho:            " + str(data["rho"]))
    print("  half_life_days: " + str(data["half_life_days"]))
    print("  fitted_at:      " + str(data["fitted_at"]))


if __name__ == "__main__":
    main()
