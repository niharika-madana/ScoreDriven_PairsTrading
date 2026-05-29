import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from analysis.ou_base import OUModelBase


class GASOU2D(OUModelBase):
    """
    GAS OU (2D): score-driven joint update of mu_t AND kappa_t.

    Model:
        s_t = kappa_t * s_{t-1} + (1 - kappa_t) * mu_t + sigma * eps_t,  eps ~ t(nu)

    Residual:
        e_t = s_t - kappa_t * s_{t-1} - (1 - kappa_t) * mu_t

    Student-t scores (partial derivatives of log-likelihood):
        common weight:  w_t = (nu + 1) / (nu * sigma^2 + e_t^2)

        score_mu_t    = w_t * e_t * (1 - kappa_t)       [d log p / d mu_t]
        score_kappa_t = w_t * e_t * (s_{t-1} - mu_t)    [d log p / d kappa_t]

    Fisher information scaling (diagonal):
        I_mu    = (nu + 1) * (1 - kappa_t)^2 / (nu * sigma^2)   (approx, evaluated at e=0)
        I_kappa = (nu + 1) * (s_{t-1} - mu_t)^2 / (nu * sigma^2)

    Scaled scores (Fisher-normalised):
        u_mu_t    = score_mu_t    / I_mu    = sigma^2 * e_t / (1 - kappa_t)  * 1/(1 + e_t^2/(nu*sigma^2))
        u_kappa_t = score_kappa_t / I_kappa = sigma^2 * e_t / (s_{t-1}-mu_t) * 1/(1 + e_t^2/(nu*sigma^2))

    GAS updates:
        mu_{t+1}    = omega_mu    + A_mu    * u_mu_t    + B_mu    * mu_t
        kappa_{t+1} = omega_kappa + A_kappa * u_kappa_t + B_kappa * kappa_t

    Long-run constraints:
        omega_mu    = (1 - B_mu)    * mu_bar       [pins mu    to training mean]
        omega_kappa = (1 - B_kappa) * kappa_bar    [pins kappa to training value]

    kappa_t is kept in (0, 1) via sigmoid at each step.

    Estimation:
        Step 1 — static MLE for (mu_bar, kappa_bar, sigma)   [same as StaticOU]
        Step 2 — MLE over (nu, A_mu, B_mu, A_kappa, B_kappa) via GAS recursion
    """

    WARMUP = 50

    def __init__(self, config: dict = None):
        super().__init__(config or {})
        self.sigma     = None
        self.nu        = None
        self.mu_bar    = None
        self.kappa_bar = None
        self.A_mu      = None
        self.B_mu      = None
        self.A_kappa   = None
        self.B_kappa   = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, spread_df: pd.DataFrame) -> "GASOU2D":
        s = spread_df['spread'].dropna().values

        # Step 1: static MLE for sigma, mu_bar, kappa_bar
        self.kappa_bar, self.sigma, self.mu_bar = self._fit_static(s)

        # Step 2: MLE over GAS parameters (nu, A_mu, B_mu, A_kappa, B_kappa)
        def neg_ll(params):
            nu      = np.exp(params[0]) + 2.0            # nu > 2
            A_mu    = np.exp(params[1])                   # A_mu > 0
            B_mu    = 1.0 / (1.0 + np.exp(-params[2]))   # B_mu in (0, 1)
            A_kappa = np.exp(params[3])                   # A_kappa > 0
            B_kappa = 1.0 / (1.0 + np.exp(-params[4]))   # B_kappa in (0, 1)
            mu_path, kappa_path = self._run_gas(s, A_mu, B_mu, A_kappa, B_kappa, nu)
            return -self._log_likelihood(s, mu_path, kappa_path, nu)

        # Initialise: nu~5, small A, high B (slow adaptation)
        init = [
            np.log(3.0),            # nu ~ 5
            np.log(0.05),           # A_mu ~ 0.05
            np.log(0.97 / 0.03),    # B_mu ~ 0.97
            np.log(0.01),           # A_kappa ~ 0.01  (kappa adapts more slowly)
            np.log(0.97 / 0.03),    # B_kappa ~ 0.97
        ]

        res = minimize(
            neg_ll, init, method='Nelder-Mead',
            options={'maxiter': 100_000, 'xatol': 1e-8, 'fatol': 1e-8}
        )

        self.nu      = np.exp(res.x[0]) + 2.0
        self.A_mu    = np.exp(res.x[1])
        self.B_mu    = 1.0 / (1.0 + np.exp(-res.x[2]))
        self.A_kappa = np.exp(res.x[3])
        self.B_kappa = 1.0 / (1.0 + np.exp(-res.x[4]))
        self.fitted  = True
        return self

    # ------------------------------------------------------------------
    # Z-score
    # ------------------------------------------------------------------

    def compute_zscore(self, df: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        s = df['spread'].values
        mu_path, _ = self._run_gas(
            s, self.A_mu, self.B_mu, self.A_kappa, self.B_kappa, self.nu
        )
        return pd.Series((s - mu_path) / self.sigma, index=df.index)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _run_gas(
        self,
        s: np.ndarray,
        A_mu: float, B_mu: float,
        A_kappa: float, B_kappa: float,
        nu: float,
    ) -> tuple:
        """
        Forward GAS recursion.
        Returns (mu_path, kappa_path), both length n.
        """
        n     = len(s)
        sigma = self.sigma

        omega_mu    = (1.0 - B_mu)    * self.mu_bar
        omega_kappa = (1.0 - B_kappa) * self.kappa_bar

        mu_path    = np.zeros(n)
        kappa_path = np.zeros(n)

        mu_path[0]    = self.mu_bar
        kappa_path[0] = self.kappa_bar

        for t in range(n - 1):
            mu_t    = mu_path[t]
            kappa_t = kappa_path[t]
            s_prev  = s[t - 1] if t > 0 else s[0]

            # Residual
            e_t = s[t] - kappa_t * s_prev - (1.0 - kappa_t) * mu_t

            # Common Student-t weight  (= (nu+1) / (nu*sigma^2 + e^2))
            denom = nu * sigma**2 + e_t**2
            w_t   = (nu + 1.0) / denom

            # Raw scores
            score_mu    = w_t * e_t * (1.0 - kappa_t)
            score_kappa = w_t * e_t * (s_prev - mu_t)

            # Fisher-information scaling (diagonal, evaluated at e=0)
            # I_mu    ~ (nu+1)*(1-kappa)^2 / (nu*sigma^2)
            # I_kappa ~ (nu+1)*(s_prev - mu)^2 / (nu*sigma^2)
            I_mu    = (nu + 1.0) * (1.0 - kappa_t)**2 / (nu * sigma**2)
            I_kappa = (nu + 1.0) * (s_prev - mu_t)**2  / (nu * sigma**2)

            # Scaled scores  (u = I^{-1} * score)
            u_mu    = score_mu    / (I_mu    + 1e-8)   # 1e-8 guards divide-by-zero
            u_kappa = score_kappa / (I_kappa + 1e-8)

            # GAS updates
            mu_next    = omega_mu    + A_mu    * u_mu    + B_mu    * mu_t
            kappa_next = omega_kappa + A_kappa * u_kappa + B_kappa * kappa_t

            # Keep kappa in (0, 1) — sigmoid projection
            kappa_next = 1.0 / (1.0 + np.exp(-kappa_next)) if not (0 < kappa_next < 1) \
                         else kappa_next

            mu_path[t + 1]    = mu_next
            kappa_path[t + 1] = kappa_next

        return mu_path, kappa_path

    def _log_likelihood(
        self,
        s: np.ndarray,
        mu_path: np.ndarray,
        kappa_path: np.ndarray,
        nu: float,
    ) -> float:
        """
        Student-t log-likelihood over [WARMUP, n).
        Vectorised for speed.
        """
        sigma  = self.sigma
        sl     = self.WARMUP          # start index
        s_t    = s[sl:]               # s_t
        s_prev = s[sl - 1:-1]         # s_{t-1}
        mu     = mu_path[sl:]
        kappa  = kappa_path[sl:]

        e = s_t - kappa * s_prev - (1.0 - kappa) * mu

        log_norm = (gammaln((nu + 1) / 2)
                    - gammaln(nu / 2)
                    - 0.5 * np.log(np.pi * nu * sigma**2))

        ll = (len(e) * log_norm
              - (nu + 1) / 2 * np.sum(np.log(1.0 + e**2 / (nu * sigma**2))))

        return float(ll)

    def _fit_static(self, s: np.ndarray) -> tuple:
        """Static Gaussian MLE for (kappa, sigma, mu) — identical to StaticOU."""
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

        kappa = 1.0 / (1.0 + np.exp(-res.x[1]))
        sigma = np.exp(res.x[2])
        mu    = res.x[0]
        return kappa, sigma, mu

    # ------------------------------------------------------------------
    # Diagnostics  
    # ------------------------------------------------------------------

    def get_paths(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns a DataFrame with the full mu_t and kappa_t paths.
        Useful for plotting time-varying parameter evolution in the paper.
        """
        self._check_fitted()
        s = df['spread'].values
        mu_path, kappa_path = self._run_gas(
            s, self.A_mu, self.B_mu, self.A_kappa, self.B_kappa, self.nu
        )
        half_life = -np.log(2) / np.log(np.clip(kappa_path, 1e-6, 1 - 1e-6))
        return pd.DataFrame({
            'mu_t':      mu_path,
            'kappa_t':   kappa_path,
            'half_life': half_life,
        }, index=df.index)
