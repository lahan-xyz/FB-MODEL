"""
Reference consumer: predict a match using ONLY dc_model.json.

No imports from this repo -- only stdlib + numpy + scipy. This is the
proof-of-portability: any project can use these weights without pulling
in dixon_coles.py or the whole pipeline.

Usage:
  python predict_from_json.py "Ajax" "PSV Eindhoven"
  python predict_from_json.py "Ajax" "PSV Eindhoven" --model path/to/model.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import poisson

DEFAULT_MODEL = Path(__file__).resolve().parent / "data" / "processed" / "dc_model.json"


def load_model(path):
    return json.loads(Path(path).read_text())


def score_matrix(model, home, away, max_goals=10):
    t = model["teams"]
    if home not in t or away not in t:
        missing = [x for x in (home, away) if x not in t]
        raise KeyError("unknown team(s): " + ", ".join(missing))

    lam = np.exp(t[home]["attack"] + t[away]["defense"] + model["home_adv"])
    mu  = np.exp(t[away]["attack"] + t[home]["defense"])
    rho = model["rho"]

    xs = np.arange(max_goals)
    m = np.outer(poisson.pmf(xs, lam), poisson.pmf(xs, mu))
    m[0, 0] *= (1 - lam * mu * rho)
    m[0, 1] *= (1 + lam * rho)
    m[1, 0] *= (1 + mu * rho)
    m[1, 1] *= (1 - rho)
    m = np.clip(m, 0, None)
    m /= m.sum()
    return m, lam, mu


def predict(model, home, away, max_goals=10):
    m, lam, mu = score_matrix(model, home, away, max_goals)
    xs = np.arange(m.shape[0])
    ex = float((m.sum(axis=1) * xs).sum())
    ey = float((m.sum(axis=0) * xs).sum())
    return {
        "expected_goals": {"home": ex, "away": ey},
        "match_probs": {
            "home": float(np.tril(m, -1).sum()),
            "draw": float(np.trace(m)),
            "away": float(np.triu(m, 1).sum()),
        },
        "over_25": float(m[(xs[:, None] + xs[None, :]) >= 3].sum()),
        "btts":    float(1 - m[0, :].sum() - m[:, 0].sum() + m[0, 0]),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("home")
    ap.add_argument("away")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args()

    model = load_model(args.model)
    out = predict(model, args.home, args.away)
    print(args.home + " vs " + args.away)
    print("  expected goals:  " + f"{out['expected_goals']['home']:.2f}" +
          " -- " + f"{out['expected_goals']['away']:.2f}")
    print("  match:           home " + f"{out['match_probs']['home']*100:.1f}%" +
          "   draw " + f"{out['match_probs']['draw']*100:.1f}%" +
          "   away " + f"{out['match_probs']['away']*100:.1f}%")
    print("  over 2.5:        " + f"{out['over_25']*100:.1f}%" +
          "     btts: " + f"{out['btts']*100:.1f}%")
