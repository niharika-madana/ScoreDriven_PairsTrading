from abc import ABC, abstractmethod
import numpy as np
import pandas as pd

class OUModelBase(ABC):
    """
    Abstract base class for all three OU models.
    Subclasses must implement fit() and compute_zscore().
    generate_signals() is shared.
    """
    
    def __init__(self, config: dict):
        self.config  = config
        self.entry_z = config.get('entry_z', 2.0)
        self.exit_z = config.get('exit_z', 0.5)
        self.stop_loss_z = config.get('stop_loss_z', 3.5)
        self.entry_z_hv = config.get('entry_z_hv', 2.5)     # high-vol regime
        self.fitted = False

    @abstractmethod
    def fit(self, spread_df:pd.DataFrame) ->"OUModelBase":
        """Estimate parameters from training data"""
        ...

    @abstractmethod
    def compute_zscore(self, df:pd.DataFrame) -> pd.Series:
        """Return z-score series aligned to df.index."""
        ...
        
    def generate_signals(self, df:pd.DataFrame, use_features:bool = True) -> pd.DataFrame:
        """
        use_features=True => utilizes regime gates + velocity confirmation
        use_features=False => pure z-score only to enter and exit trades
        Returns 'zscore' and 'signal' columns added.
        """

        self._check_fitted()

        out = df.copy()
        out['zscore'] = self.compute_zscore(df)

        zscores = out['zscore'].values
        regimes = out['regime'].values if 'regime' in out.columns else np.zeros(len(out), dtype=int)
        velocity = out['velocity'].values  if 'velocity'  in out.columns else np.zeros(len(out))
        hl_z     = out['hl_zscore'].values if 'hl_zscore' in out.columns else np.zeros(len(out))

        signals = np.zeros(len(out), dtype=int)
        position = 0

        for t in range(len(out)):
            z = zscores[t]

            if np.isnan(z):
                signals[t] = position
                continue

            # EXITS
            if position !=0:
                if abs(z) < self.exit_z:
                    position = 0
                elif abs(z) > self.stop_loss_z:
                    position = 0
                elif use_features and not np.isnan(hl_z[t]) and hl_z[t] > 2.0:
                    position = 0
            # ENTRIES
            if position ==0:
                if use_features:
                    if regimes[t] == 2:
                        signals[t] = position
                        continue
                    threshold = self.entry_z_hv if regimes[t]==1 else self.entry_z
                    vel = velocity[t]
                    if not np.isnan(vel):
                        if z > +threshold and vel > -0.05:
                            position = -1                       # spread too high => short
                        elif z < -threshold and vel < +0.05:
                            position = +1                       # spread too low => long
                else:
                    if z > +self.entry_z:
                        position = -1
                    elif z < -self.entry_z:
                        position = +1

            signals[t] = position
        out['signal'] = signals

        return out

    def _check_fitted(self):
        if not self.fitted:
            raise RuntimeError(f'[{self.__class__.__name__}] Call fit() before generate_signals().')