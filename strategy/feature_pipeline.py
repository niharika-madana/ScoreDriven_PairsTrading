import numpy as np
import pandas as pd


class FeaturePipeline:
    """
    Always computes all features — the use_features toggle
    lives in the signal filter (OUModelBase), not here.
    """

    def __init__(
        self,
        short_window: int    = 20,
        long_window: int     = 60,
        hl_window: int       = 60,
        hl_hist_window: int  = 120,
        vol_threshold: float = 1.2,
        hl_z_threshold: float = 2.0,
    ):
        self.short_window    = short_window
        self.long_window     = long_window
        self.hl_window       = hl_window
        self.hl_hist_window  = hl_hist_window
        self.vol_threshold   = vol_threshold
        self.hl_z_threshold  = hl_z_threshold

    def run(self, spread_df: pd.DataFrame) -> pd.DataFrame:
        if 'spread' not in spread_df.columns:
            raise ValueError("[FeaturePipeline] 'spread' column not found.")

        df = spread_df.copy()
        s  = df['spread']

        # Spread dynamics
        df['velocity'] = s.diff()
        df['accel']    = df['velocity'].diff()

        # Volatility regime
        df['vol_short'] = s.rolling(self.short_window).std()
        df['vol_long']  = s.rolling(self.long_window).std()
        df['vol_ratio'] = df['vol_short'] / df['vol_long']

        # Rolling half-life
        df['rolling_hl'] = s.rolling(self.hl_window).apply(
            self._hl_from_window, raw=True
        )

        # HL z-score
        hl             = df['rolling_hl']
        df['hl_zscore'] = (hl - hl.rolling(self.hl_hist_window).mean()) \
                         / hl.rolling(self.hl_hist_window).std()

        # Regime: 0=normal, 1=high vol, 2=HL decay (overrides 1)
        regime = pd.Series(0, index=df.index, dtype=int)
        regime[df['vol_ratio']  > self.vol_threshold]  = 1
        regime[df['hl_zscore']  > self.hl_z_threshold] = 2
        df['regime'] = regime

        return df

    @staticmethod
    def _hl_from_window(x: np.ndarray) -> float:
        phi = np.corrcoef(x[1:], x[:-1])[0, 1]
        phi = np.clip(abs(phi), 0.001, 0.999)
        return -np.log(2) / np.log(phi)
