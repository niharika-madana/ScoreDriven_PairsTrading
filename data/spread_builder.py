import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

class SpreadBuilder:
    """ 
    Turns two clean price series into a spread DataFrame.
    Stores the hedge ratio so that it can be inspected or reused.
    """
    def __init__(self, use_log_prices: bool = True):
        # Log prices are stationary in returns and regression is more stable
        self.use_log_prices = use_log_prices
        self.hedge_ratio_ = None

    def build(self, prices: pd.DataFrame) -> pd.DataFrame:
        if prices.shape[1] != 2:
            raise ValueError(f"[SpreadBuilder] Exactly two tickers required.")

        a, b = prices.columns[0], prices.columns[1]

        if self.use_log_prices:
            pa = np.log(prices[a])
            pb = np.log(prices[b])
        else:
            pa = prices[a]
            pb = prices[b]

        # OLS regress A on B to get teh hedge ratio
        model = LinearRegression().fit(pb.values.reshape(-1, 1), pa.values)
        self.hedge_ratio_ = round(model.coef_[0], 6)

        spread = pa - self.hedge_ratio_*pb
        spread.name = "spread"

        return pd.DataFrame({
            "price_a": prices[a],
            "price_b": prices[b],
            "log_a":   pa,
            "log_b":   pb,
            "spread":  spread
        })
        