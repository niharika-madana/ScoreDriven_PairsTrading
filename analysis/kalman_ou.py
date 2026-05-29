import numpy as np
import pandas as pd
from scipy.optimize import minimize

from analysis.ou_base import OUModelBase

class KalmanOU(OUModelBase):
    """
    Kalman-adaptive OU: mu_t is a latent random-walk state tracked by a Kalman filter.

    State-space:
        Transition:   mu_t = mu_{t-1} + eta_t,          eta ~ N(0, tau²)
        Observation:  y_t  = H·mu_t + eps_t,            eps ~ N(0, sigma²)
                      where y_t = s_t - kappa·s_{t-1},  H = 1 - kappa

    Kalman recursions:
        Predict:  P̂ = P + tau²
        Update:   K          = H·P̂ / (H²·P̂ + sigma²)
                  mu_{t|t}   = mu_{t-1} + K·(y_t - H·mu_{t-1})
                  P_{t|t}    = (1 - K·H)·P̂

    kappa, sigma: estimated via static MLE (same as StaticOU)
    tau:          state-noise std, estimated via grid-search MLE
    """

    WARMUP = 50

    def __init__(self, config: dict = None):
        super().__init__(config or {})
        self.kappa = None
        self.sigma = None
        self.tau   = None
        self.mu0   = None

    # Fit
    def fit(self, spread_df: pd.DataFrame) -> "KalmanOU":
        s = spread_df['spread'].dropna().values

        # Step 1: static MLE for kappa, sigma, mu0
        self.kappa, self.sigma, self.mu0 = self._fit_static(s)

        # Step 2: grid-search MLE for tau
        tau_grid = np.concatenate([
            np.logspace(-8, -4, 100),
            np.logspace(-4,  1, 100),
        ])
        ll_grid  = [self._run_filter(tau, s)[2] for tau in tau_grid]
        self.tau = tau_grid[int(np.argmax(ll_grid))]

        self.fitted = True
        return self

    # Z-Score computation
    def compute_zscore(self, df: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        s        = df['spread'].values
        mu_path, _, _ = self._run_filter(self.tau, s)
        return pd.Series((s - mu_path) / self.sigma, index=df.index)

    # Internal stuff
    def _fit_static(self, s: np.ndarray) -> tuple:
        """MLE for (kappa, sigma, mu) — identical to StaticOU.fit()."""
        n = len(s)

        def neg_ll(params):
            mu    = params[0]
            kappa = 1.0 / (1.0 + np.exp(-params[1]))
            sigma = np.exp(params[2])
            pred  = mu + kappa * (s[:-1] - mu)
            resid = s[1:] - pred
            return (0.5 * (n-1) * np.log(2*np.pi)
                    + (n-1) * np.log(sigma)
                    + 0.5 * np.sum(resid**2) / sigma**2)

        init = [s.mean(), np.log(0.95 / 0.05), np.log(np.diff(s).std())]
        res  = minimize(neg_ll, init, method='Nelder-Mead',
                        options={'maxiter': 50_000, 'xatol': 1e-9, 'fatol': 1e-9})

        kappa = 1.0 / (1.0 + np.exp(-res.x[1]))
        sigma = np.exp(res.x[2])
        mu    = res.x[0]
        return kappa, sigma, mu

    def _run_filter(self, tau: float, s: np.ndarray) -> tuple:
        """Forward Kalman filter. Returns (mu_path, var_path, log_likelihood)."""
        n      = len(s)
        kappa  = self.kappa
        sigma  = self.sigma

        mu_path  = np.zeros(n)
        var_path = np.zeros(n)
        mu_path[0]  = self.mu0
        var_path[0] = sigma**2 * 100        # diffuse prior

        ll = 0.0
        for t in range(1, n):
            mp = mu_path[t-1]
            vp = var_path[t-1] + tau**2     # predicted variance

            s_pred = mp + kappa * (s[t-1] - mp)           # predicted spread
            F      = (1 - kappa)**2 * vp + sigma**2        # innovation variance
            e      = s[t] - s_pred                         # innovation

            if t >= self.WARMUP:
                ll += -0.5 * (np.log(2 * np.pi * F) + e**2 / F)

            K            = vp * (1 - kappa) / F
            mu_path[t]   = mp + K * e
            var_path[t]  = (1 - K * (1 - kappa)) * vp

        return mu_path, var_path, ll