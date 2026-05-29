import numpy as np
import pandas as pd 
from scipy.optimize import minimize

from analysis.ou_base import OUModelBase

class StaticOU(OUModelBase):
    """
    Estimates (mu, kappa, sigma) once on training data via MLE.
    Parameters are frozen after fit() - no adaptation to spread drift post training.

    Model:  s_t = mu + kappa*(s_{t-1} - mu) + sigma*eps_t,  eps_t ~ N(0,1)
    Z-score: z_t = (s_t - mu) / sigma
    """

    def __init__(self, config: dict = None):
        super().__init__(config or {})
        self.mu    = None
        self.kappa = None
        self.sigma = None
        self.hl    = None
        self.ll    = None   # maximised log-likelihood
        self.aic   = None   # Akaike Information Criterion
        self.bic   = None   # Bayesian Information Criterion

    def fit(self, spread_df: pd.DataFrame) -> "StaticOU":
        s = spread_df['spread'].dropna().values
        n = len(s)
        k = 3               # number of free parameters: mu, kappa, sigma

        def neg_ll(params):
            mu    = params[0]
            kappa = 1.0 / (1.0 + np.exp(-params[1]))   # sigmoid -> (0, 1)
            sigma = np.exp(params[2])                   # exp -> positive
            pred  = mu + kappa * (s[:-1] - mu)
            resid = s[1:] - pred
            return (0.5 * (n - 1) * np.log(2 * np.pi)
                    + (n - 1) * np.log(sigma)
                    + 0.5 * np.sum(resid ** 2) / sigma ** 2)

        init = [s.mean(), np.log(0.95 / 0.05), np.log(np.diff(s).std())]
        res  = minimize(neg_ll, init, method='Nelder-Mead',
                        options={'maxiter': 50_000, 'xatol': 1e-9, 'fatol': 1e-9})

        self.mu    = res.x[0]
        self.kappa = 1.0 / (1.0 + np.exp(-res.x[1]))
        self.sigma = np.exp(res.x[2])
        self.hl    = -np.log(2) / np.log(self.kappa)

        self.ll    = -res.fun                       # maximised log-likelihood
        self.aic   = 2 * k - 2 * self.ll            # AIC  = 2k - 2*LL
        self.bic   = k * np.log(n) - 2 * self.ll   # BIC  = k*ln(n) - 2*LL

        self.fitted = True
        return self

    def compute_zscore(self, df: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        return (df['spread'] - self.mu) / self.sigma