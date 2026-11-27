"""Dixon-Coles Poisson model with low-score dependency correction (rho)."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson


def _tau(x, y, lam, mu, rho):
    if x == 0 and y == 0: return 1 - lam * mu * rho
    if x == 0 and y == 1: return 1 + lam * rho
    if x == 1 and y == 0: return 1 + mu * rho
    if x == 1 and y == 1: return 1 - rho
    return 1.0


class DixonColes:
    def __init__(self, max_goals=10):
        self.max_goals = max_goals
        self.attack, self.defense = {}, {}
        self.home_adv = 0.0
        self.rho = 0.0
        self.converged = False

    def fit(self, df, half_life_days=365):
        teams = sorted(set(df['home_team']) | set(df['away_team']))
        t2i = {t: i for i, t in enumerate(teams)}
        n = len(teams)

        max_date = df['date'].max()
        days = (max_date - df['date']).dt.days.values
        w = 0.5 ** (days / half_life_days)

        hi = df['home_team'].map(t2i).values
        ai = df['away_team'].map(t2i).values
        hg = df['home_goals'].astype(int).values
        ag = df['away_goals'].astype(int).values

        def unpack(p):
            return p[:n], p[n:2*n], p[2*n], p[2*n+1]

        def nll(p):
            atk, dfn, gamma, rho = unpack(p)
            lam = np.exp(np.clip(atk[hi] + dfn[ai] + gamma, -10, 10))
            mu  = np.exp(np.clip(atk[ai] + dfn[hi], -10, 10))
            ll = poisson.logpmf(hg, lam) + poisson.logpmf(ag, mu)
            corr = np.ones_like(lam)
            m = (hg == 0) & (ag == 0); corr[m] = 1 - lam[m] * mu[m] * rho
            m = (hg == 0) & (ag == 1); corr[m] = 1 + lam[m] * rho
            m = (hg == 1) & (ag == 0); corr[m] = 1 + mu[m] * rho
            m = (hg == 1) & (ag == 1); corr[m] = 1 - rho
            corr = np.clip(corr, 1e-9, None)
            reg = 0.01 * ((atk ** 2).sum() + (dfn ** 2).sum())
            return -(w * (ll + np.log(corr))).sum() + reg

        x0 = np.concatenate([np.zeros(n), np.zeros(n), [0.2], [0.0]])
        bounds = [(-3, 3)] * (2 * n) + [(0.0, 1.0), (-0.5, 0.5)]
        res = minimize(nll, x0, method='L-BFGS-B', bounds=bounds,
                       options={'maxiter': 300, 'ftol': 1e-7})
        atk, dfn, gamma, rho = unpack(res.x)
        m = atk.mean()
        atk -= m; dfn += m
        self.attack = dict(zip(teams, atk))
        self.defense = dict(zip(teams, dfn))
        self.home_adv = float(gamma)
        self.rho = float(rho)
        self.converged = bool(res.success)
        return self

    def predict(self, home, away):
        if home not in self.attack or away not in self.attack:
            return np.array([1/3, 1/3, 1/3])
        lam = float(np.exp(self.attack[home] + self.defense[away] + self.home_adv))
        mu  = float(np.exp(self.attack[away] + self.defense[home]))
        mg = self.max_goals
        score = np.outer(poisson.pmf(np.arange(mg + 1), lam),
                         poisson.pmf(np.arange(mg + 1), mu))
        for x in range(min(2, mg + 1)):
            for y in range(min(2, mg + 1)):
                score[x, y] *= _tau(x, y, lam, mu, self.rho)
        score = np.clip(score, 0.0, None)
        ph = np.tril(score, -1).sum()
        pd_ = np.trace(score)
        pa = np.triu(score, 1).sum()
        s = ph + pd_ + pa
        return np.array([ph, pd_, pa]) / s
