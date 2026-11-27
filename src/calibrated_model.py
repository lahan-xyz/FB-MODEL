"""
Calibrated DC model: Dixon-Coles + Poisson GLM stacker with features.

Design:
  - Fit DC (baseline) to get lam_dc, mu_dc
  - Fit Poisson GLM on log(actual) with offset log(lam_dc) and features
    -> learns residual signal + variance calibration
  - Nested K-fold within the training set to generate out-of-fold (OOF)
    lam_dc / mu_dc, so the GLM never sees leakage from its own team params

Interface:
  m = CalibratedDCModel(feature_cols)
  m.fit(train_df)
  m.predict_match(row) -> dict(ex_h, ex_a, p_home, p_draw, p_away, matrix)

The base DixonColes.predict_goals / predict are untouched for
backwards compatibility.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from dixon_coles import DixonColes


class PoissonGLM:
    def __init__(self, l2=1.0):
        self.l2 = float(l2)

    def fit(self, X, y, offset=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        if offset is None:
            offset = np.zeros(n)
        offset = np.asarray(offset, dtype=float)
        Xa = np.column_stack([np.ones(n), X])

        def negll(beta):
            eta = Xa @ beta + offset
            mu = np.exp(np.clip(eta, -20, 20))
            ll = np.sum(y * eta - mu)                  # drop log(y!)
            reg = 0.5 * self.l2 * np.sum(beta[1:] ** 2)
            return -(ll - reg)

        res = minimize(negll, np.zeros(p + 1), method="L-BFGS-B")
        self.beta_ = res.x
        return self

    def predict(self, X, offset=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        if offset is None:
            offset = np.zeros(n)
        offset = np.asarray(offset, dtype=float)
        Xa = np.column_stack([np.ones(n), X])
        eta = Xa @ self.beta_ + offset
        return np.exp(np.clip(eta, -20, 20))


class CalibratedDCModel:
    def __init__(self, feature_cols, dc_kwargs=None, l2=1.0, n_folds=3,
                 standardize=True):
        self.feature_cols = list(feature_cols)
        self.dc_kwargs = dc_kwargs or {}
        self.l2 = float(l2)
        self.n_folds = int(n_folds)
        self.standardize = bool(standardize)

    def _prep_features(self, df):
        X = df[self.feature_cols].astype(float).values
        if self.standardize:
            X = (X - self.feat_mean_) / self.feat_std_
        return X

    def fit(self, train_df):
        df = train_df.sort_values("date").reset_index(drop=True)
        n = len(df)

        # --- impute NaN with column mean (ignoring NaN), then standardize
        X_raw = df[self.feature_cols].astype(float).values
        self.feat_mean_ = np.nanmean(X_raw, axis=0)
        self.feat_mean_ = np.where(np.isnan(self.feat_mean_), 0.0, self.feat_mean_)
        X_imp = np.where(np.isnan(X_raw), self.feat_mean_, X_raw)
        self.feat_std_  = X_imp.std(axis=0)
        self.feat_std_[self.feat_std_ == 0] = 1.0
        X = (X_imp - self.feat_mean_) / self.feat_std_

        # --- K-fold OOF predictions of lam/mu from DC
        oof_lam = np.zeros(n)
        oof_mu  = np.zeros(n)
        order = np.arange(n)
        folds = np.array_split(order, self.n_folds)

        for k in range(self.n_folds):
            val_idx = folds[k]
            tr_idx = np.concatenate([folds[i] for i in range(self.n_folds)
                                     if i != k])
            dc_k = DixonColes(**self.dc_kwargs).fit(df.iloc[tr_idx])
            for i in val_idx:
                r = df.iloc[i]
                lam, mu = dc_k._rate(r["home_team"], r["away_team"])
                oof_lam[i] = lam
                oof_mu[i]  = mu

        # --- fit GLMs on OOF
        y_h = df["home_goals"].astype(float).values
        y_a = df["away_goals"].astype(float).values
        self.glm_h = PoissonGLM(self.l2).fit(X, y_h, offset=np.log(oof_lam))
        self.glm_a = PoissonGLM(self.l2).fit(X, y_a, offset=np.log(oof_mu))

        # --- final DC on full train
        self.dc_ = DixonColes(**self.dc_kwargs).fit(df)
        return self

    def predict_match(self, row):
        """row: Series/DataFrame row containing team names + feature_cols."""
        lam, mu = self.dc_._rate(row["home_team"], row["away_team"])
        x = row[self.feature_cols].astype(float).values.reshape(1, -1).copy()
        if self.standardize:
            x = np.where(np.isnan(x), self.feat_mean_, x)
            x = (x - self.feat_mean_) / self.feat_std_
        ex = float(self.glm_h.predict(x, offset=np.log(lam))[0])
        ey = float(self.glm_a.predict(x, offset=np.log(mu))[0])
        m = self.dc_._score_matrix(ex, ey)
        return {
            "ex_h": ex, "ex_a": ey,
            "p_home": float(np.tril(m, -1).sum()),
            "p_draw": float(np.trace(m)),
            "p_away": float(np.triu(m, 1).sum()),
            "matrix": m,
        }
