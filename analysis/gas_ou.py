import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from analysis.ou_base import OUModelBase

class GASOU(OUModelBase):
    """
    GAS OU: score-driven update of mu_t with Student-t innovations.

    Model:      s_t = kappa*s_{t-1} + (1-kappa)*mu_t + sigma*eps_t,  eps ~ t(nu)
    Residual:   e_t = s_t - kappa*s_{t-1} - (1-kappa)*mu_t
    Score:      u_t = sigma²*(nu+3)*e_t / (nu*sigma² + e_t²)    ← bounded influence
    Update:     mu_{t+1} = omega + A*u_t + B*mu_t
    Constraint: omega = (1-B)*mu_bar   ← pins long-run mean to training mean

    Key property: u_t is bounded — large e_t are down-weighted (unlike Kalman).
    As nu → inf, Student-t → Gaussian and GAS update → Kalman filter (proof).
    """
    WARMUP = 50
    def __init__(self, config: dict = None):
        super().__init__(config or {})
        self.kappa = None
        self.nu = None
        self.sigma = None
        self.A = None
        self.B = None
        self.mu_bar = None

    # Fit
    def fit(self, spread_df: pd.DataFrame) -> "GASOU":
        s = spread_df['spread'].dropna().values
        # Step 1: static MLE for kappa, sigma, mu_bar
        self.kappa, self.sigma, self.mu_bar = self._fit_static(s)
        # Step 2: MLE over (nu, A, B) via GAS recursion
        def neg_ll(params):
            nu = np.exp(params[0]) + 2.0           # nu > 2 (finite variance)
            A  = np.exp(params[1])                  # A > 0
            B  = 1.0 / (1.0 + np.exp(-params[2]))  # B in (0, 1)
            mu_path = self._run_gas(s, A, B, nu)
            return -self._log_likelihood(s, mu_path, nu)
        init = [
            np.log(3.0),            # nu ~ 5
            np.log(0.1),            # A ~ 0.1
            np.log(0.97 / 0.03),    # B ~ 0.97
        ]
        res = minimize(neg_ll, init, method='Nelder-Mead',
                       options={'maxiter': 50_000, 'xatol': 1e-9, 'fatol': 1e-9})

        self.nu = np.exp(res.x[0]) + 2.0
        self.A  = np.exp(res.x[1])
        self.B  = 1.0 / (1.0 + np.exp(-res.x[2]))
        self.fitted = True
        return self

    # Z-Score
    def compute_zscore(self, df: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        s       = df['spread'].values
        mu_path = self._run_gas(s, self.A, self.B, self.nu)
        return pd.Series((s - mu_path) / self.sigma, index=df.index)

    # Internals

    def _run_gas(self, s: np.ndarray, A: float, B: float, nu: float) -> np.ndarray:
        n      = len(s)
        kappa  = self.kappa
        sigma  = self.sigma
        omega  = (1.0 - B) * self.mu_bar   # long-run mean constraint

        mu_path    = np.zeros(n)
        mu_path[0] = self.mu_bar

        for t in range(n - 1):
            s_prev = s[t - 1] if t > 0 else s[0]
            e_t    = s[t] - kappa * s_prev - (1.0 - kappa) * mu_path[t]
            # Student-t bounded-influence score
            u_t    = sigma**2 * (nu + 3) * e_t / (nu * sigma**2 + e_t**2)
            mu_path[t + 1] = omega + A * u_t + B * mu_path[t]

        return mu_path

    def _log_likelihood(self, s: np.ndarray, mu_path: np.ndarray, nu: float) -> float:
        kappa = self.kappa
        sigma = self.sigma

        # Vectorised over [WARMUP, n) for speed
        e = (s[self.WARMUP:]
             - kappa * s[self.WARMUP - 1:-1]
             - (1.0 - kappa) * mu_path[self.WARMUP:])

        log_norm = (gammaln((nu + 1) / 2) - gammaln(nu / 2)
                    - 0.5 * np.log(np.pi * nu * sigma**2))

        return float(len(e) * log_norm
                     - (nu + 1) / 2 * np.sum(np.log(1.0 + e**2 / (nu * sigma**2))))

    def _fit_static(self, s: np.ndarray) -> tuple:
        n = len(s)

        def neg_ll(params):
            mu    = params[0]
            kappa = 1.0 / (1.0 + np.exp(-params[1]))
            sigma = np.exp(params[2])
            pred  = mu + kappa * (s[:-1] - mu)
            resid = s[1:] - pred
            return (0.5 * (n - 1) * np.log(2 * np.pi)
                    + (n - 1) * np.log(sigma)
                    + 0.5 * np.sum(resid**2) / sigma**2)

        init = [s.mean(), np.log(0.95 / 0.05), np.log(np.diff(s).std())]
        res  = minimize(neg_ll, init, method='Nelder-Mead',
                        options={'maxiter': 50_000, 'xatol': 1e-9, 'fatol': 1e-9})

        return (1.0 / (1.0 + np.exp(-res.x[1])),
                np.exp(res.x[2]),
                res.x[0])
