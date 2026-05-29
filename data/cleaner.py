import numpy as np
import pandas as pd

class Cleaner:
    """
    Fixes data quality issues in the raw price data
    Operates on a datafram of closing prices
    """

    def __init__(self, max_gap_days: int = 3, zscore_outlier_threshold: float = 5.0):
        self.max_gap_days = max_gap_days
        self.zscore_outlier_threshold = zscore_outlier_threshold

    def clean(self, prices: pd.DataFrame) -> pd.DataFrame:
        df = prices.copy()

        # Align to a common date index and 
        # drop any day where EITHER stock has no close price data
        df = df.dropna(how='any')

        # Forward-fill any small gaps
        df = df.ffill(limit=self.max_gap_days)
        df = df.dropna()

        # Remove outlier prices(threshold for daily returns being 5 std devs)
        for col in df.columns:
            returns = df[col].pct_change()
            z       = (returns - returns.mean()) / returns.std()
            bad     = z.abs() > self.zscore_outlier_threshold
            if bad.any():
                print(f"[Cleaner] {bad.sum()} outlier(s) removed from {col}")
                df.loc[bad, col] = np.nan
                df[col] = df[col].interpolate(method="time")
        
        # Ensure prices are strictly positive
        if (df<=0.0).any().any():
            raise ValueError(f"[Cleaner] Non-positive prices detected after cleaning.")
        
        return df
