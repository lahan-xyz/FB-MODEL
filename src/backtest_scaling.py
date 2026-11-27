"""
Minimal 2-param scaling calibration on top of DC.
  log(E[goals]) = a + b * log(lam_dc)         (b learns over/under-dispersion)
Fit per side per split, using 3-fold OOF for honesty.
Same walk-forward protocol; same metrics as backtest_calibrated.
Checkpoints after every league-year split.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from backtest_goals import load_data, TEST_YEARS
from dixon_coles import DixonColes
from calibrated_model import PoissonGLM

PROCESSED = Path(__file__).parent / "data" / "processed"


def _fit_oof_rates(df, n_folds=3):
    n = len(df)
    oof_lam = np.zeros(n); oof_mu = np.zeros(n)
    folds = np.array_split(np.arange(n), n_folds)
    for k in range(n_folds):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[i] for i in range(n_folds) if i != k])
        dc_k = DixonColes().fit(df.iloc[tr_idx])
        for i in val_idx:
            r = df.iloc[i]
            oof_lam[i], oof_mu[i] = dc_k._rate(r["home_team"], r["away_team"])
    return oof_lam, oof_mu


class ScalingDC:
    def __init__(self, n_folds=3):
        self.n_folds = n_folds

    def fit(self, df):
        df = df.sort_values("date").reset_index(drop=True)
        oof_lam, oof_mu = _fit_oof_rates(df, self.n_folds)
        yh = df["home_goals"].astype(float).values
        ya = df["away_goals"].astype(float).values
        Xh = np.log(oof_lam).reshape(-1, 1)
        Xa = np.log(oof_mu).reshape(-1, 1)
        self.glm_h = PoissonGLM(0.0).fit(Xh, yh)
        self.glm_a = PoissonGLM(0.0).fit(Xa, ya)
        self.dc_ = DixonColes().fit(df)
        return self

    def predict(self, home, away):
        lam, mu = self.dc_._rate(home, away)
        ex = float(self.glm_h.predict(np.array([[np.log(lam)]]))[0])
        ey = float(self.glm_a.predict(np.array([[np.log(mu)]]))[0])
        m = self.dc_._score_matrix(ex, ey)
        return ex, ey, m


def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def eval_split(league, year, train, test):
    if len(train) < 100 or len(test) == 0:
        return None

    base = DixonColes().fit(train)
    cal  = ScalingDC(n_folds=3).fit(train)

    yh = test["home_goals"].astype(float).values
    ya = test["away_goals"].astype(float).values
    b_ph, b_pa, b_ll = [], [], []
    c_ph, c_pa, c_ll = [], [], []

    for _, r in test.iterrows():
        bm = base.predict_score_matrix(r["home_team"], r["away_team"])
        k = bm.shape[0]; xs = np.arange(k)
        b_ph.append(float((bm.sum(axis=1) * xs).sum()))
        b_pa.append(float((bm.sum(axis=0) * xs).sum()))
        b_ll.append(np.log(max(bm[int(r["home_goals"]), int(r["away_goals"])], 1e-12)))

        ex, ey, m = cal.predict(r["home_team"], r["away_team"])
        c_ph.append(ex); c_pa.append(ey)
        c_ll.append(np.log(max(m[int(r["home_goals"]), int(r["away_goals"])], 1e-12)))

    return {
        "league": league, "year": year, "n_test": len(test),
        "base_poisson_ll": float(np.mean(b_ll)),
        "cal_poisson_ll":  float(np.mean(c_ll)),
        "base_rmse_h": _rmse(yh, b_ph), "base_rmse_a": _rmse(ya, b_pa),
        "cal_rmse_h":  _rmse(yh, c_ph), "cal_rmse_a":  _rmse(ya, c_pa),
        "b_home": float(cal.glm_h.beta_[1]), "b_away": float(cal.glm_a.beta_[1]),
        "a_home": float(cal.glm_h.beta_[0]), "a_away": float(cal.glm_a.beta_[0]),
    }


def main():
    df = load_data()
    ck = PROCESSED / "backtest_scaling.csv"
    rows = []
    done = set()
    if ck.exists():
        rows = pd.read_csv(ck).to_dict("records")
        done = {(r["league"], int(r["year"])) for r in rows}
        print("resuming, have " + str(len(done)))

    for league, ldf in df.groupby("league"):
        ldf = ldf.sort_values("date")
        for year in TEST_YEARS:
            if (league, year) in done:
                continue
            print("[run] " + league + " " + str(year), flush=True)
            r = eval_split(league, year,
                           ldf[ldf["date"].dt.year < year],
                           ldf[ldf["date"].dt.year == year])
            if r:
                rows.append(r)
                pd.DataFrame(rows).to_csv(ck, index=False)
                print("  b_home=" + f"{r['b_home']:.3f}" +
                      " b_away=" + f"{r['b_away']:.3f}" +
                      " LL=" + f"{r['cal_poisson_ll']:.3f}" +
                      " (base " + f"{r['base_poisson_ll']:.3f})", flush=True)

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print()
    print("=== Scaling vs base ===")
    print(res.round(3).to_string(index=False))
    print()
    print("=== Aggregates ===")
    print(res[["base_poisson_ll","cal_poisson_ll",
               "base_rmse_h","cal_rmse_h","base_rmse_a","cal_rmse_a"]].mean().round(4).to_string())
    print()
    print("mean b_home=" + f"{res['b_home'].mean():.3f}" +
          "  mean b_away=" + f"{res['b_away'].mean():.3f}")


if __name__ == "__main__":
    main()
