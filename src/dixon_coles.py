"""
Dixon-Coles Poisson model with low-score correction.

Adds goal-level prediction on top of the classic H/D/A output:

    predict_goals(home, away)          -> (E[X], E[Y])  expected goals
    predict_score_matrix(home, away)   -> (M x M) ndarray of P(score = x,y)
    predict_scoreline(home, away)      -> (x, y, prob) most likely scoreline
    predict(home, away)                -> [p_home, p_draw, p_away]  (unchanged)

Because of the tau correction, E[X] != lam exactly. predict_goals() returns
E[X] computed from the corrected score matrix, so the goal forecast is
consistent with the same distribution we use for H/D/A.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


class DixonColes:
    def __init__(self, half_life_days=365.0, reg=0.01, max_goals=15):
        self.half_life_days = float(half_life_days)
        self.reg = float(reg)
        self.max_goals = int(max_goals)

    # --------------------------------------------------------------- fit
    def fit(self, df, date_col="date", home_col="home_team",
            away_col="away_team", hg_col="home_goals", ag_col="away_goals"):
        df = df.dropna(subset=[date_col, home_col, away_col, hg_col, ag_col])
        df = df.sort_values(date_col).reset_index(drop=True)

        teams = sorted(set(df[home_col]) | set(df[away_col]))
        self.teams_ = teams
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)

        hi = df[home_col].map(idx).values
        ai = df[away_col].map(idx).values
        hg = df[hg_col].values.astype(int)
        ag = df[ag_col].values.astype(int)

        dates = pd.to_datetime(df[date_col])
        days_ago = (dates.max() - dates).dt.days.values.astype(float)
        w = np.exp(-np.log(2.0) * days_ago / self.half_life_days)

        def unpack(p):
            atk = np.empty(n)
            atk[:-1] = p[:n - 1]
            atk[-1] = -p[:n - 1].sum()          # sum-to-zero constraint
            dfn = p[n - 1: 2 * n - 1]
            home_adv = p[2 * n - 1]
            rho = p[2 * n]
            return atk, dfn, home_adv, rho

        def neg_log_lik(p):
            atk, dfn, home_adv, rho = unpack(p)
            lam = np.exp(atk[hi] + dfn[ai] + home_adv)
            mu = np.exp(atk[ai] + dfn[hi])

            # Poisson log-lik (drop log(y!) constants)
            ll = -lam + hg * np.log(lam) - mu + ag * np.log(mu)

            # tau (low-score correction)
            tau = np.ones_like(lam)
            m00 = (hg == 0) & (ag == 0)
            m01 = (hg == 0) & (ag == 1)
            m10 = (hg == 1) & (ag == 0)
            m11 = (hg == 1) & (ag == 1)
            tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
            tau[m01] = 1.0 + lam[m01] * rho
            tau[m10] = 1.0 + mu[m10] * rho
            tau[m11] = 1.0 - rho
            tau = np.clip(tau, 1e-10, None)
            ll += np.log(tau)

            reg = 0.5 * self.reg * (np.sum(atk ** 2) + np.sum(dfn ** 2))
            return -np.sum(w * ll) + reg

        x0 = np.zeros(2 * n + 1)
        bounds = [(None, None)] * (2 * n) + [(-0.5, 0.5)]
        res = minimize(neg_log_lik, x0, method="L-BFGS-B", bounds=bounds)

        atk, dfn, home_adv, rho = unpack(res.x)
        self.attack_ = atk
        self.defense_ = dfn
        self.home_adv_ = float(home_adv)
        self.rho_ = float(rho)
        self.fit_result_ = res
        return self

    # ----------------------------------------------------------- helpers
    def _rate(self, home, away):
        def a(t):
            return self.attack_[self.teams_.index(t)] if t in self.teams_ else 0.0
        def d(t):
            return self.defense_[self.teams_.index(t)] if t in self.teams_ else 0.0
        lam = np.exp(a(home) + d(away) + self.home_adv_)
        mu = np.exp(a(away) + d(home))
        return float(lam), float(mu)

    def _score_matrix(self, lam, mu):
        k = self.max_goals
        px = poisson.pmf(np.arange(k), lam)
        py = poisson.pmf(np.arange(k), mu)
        m = np.outer(px, py)
        m[0, 0] *= (1.0 - lam * mu * self.rho_)
        m[0, 1] *= (1.0 + lam * self.rho_)
        m[1, 0] *= (1.0 + mu * self.rho_)
        m[1, 1] *= (1.0 - self.rho_)
        m = np.clip(m, 0.0, None)
        s = m.sum()
        return m / s if s > 0 else m

    # --------------------------------------------------------- predict
    def predict_score_matrix(self, home, away):
        lam, mu = self._rate(home, away)
        return self._score_matrix(lam, mu)

    def predict_goals(self, home, away):
        """Return (E[home_goals], E[away_goals]) from the corrected matrix."""
        m = self.predict_score_matrix(home, away)
        x = np.arange(self.max_goals)
        ex = float((m.sum(axis=1) * x).sum())
        ey = float((m.sum(axis=0) * x).sum())
        return ex, ey

    def predict(self, home, away):
        """Return [p_home, p_draw, p_away] (backwards-compatible)."""
        m = self.predict_score_matrix(home, away)
        return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])

    def predict_scoreline(self, home, away):
        m = self.predict_score_matrix(home, away)
        i, j = np.unravel_index(np.argmax(m), m.shape)
        return int(i), int(j), float(m[i, j])

    def log_prob_score(self, home, away, hg, ag):
        """log P(actual score = hg, ag) under the model (with tau)."""
        if hg >= self.max_goals or ag >= self.max_goals:
            return float("-inf")
        m = self.predict_score_matrix(home, away)
        p = m[int(hg), int(ag)]
        return float(np.log(p)) if p > 0 else float("-inf")
