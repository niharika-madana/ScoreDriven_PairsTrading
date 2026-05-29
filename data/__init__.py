# data/__init__.py

from data.fetcher import Fetcher
from data.cleaner import Cleaner
from data.spread_builder import SpreadBuilder

import pandas as pd

class DataPipeline():
    """
    Single entry point to the data layer.
    engine.py calls DataPipeline.run() and gets back
    a clean spread dataframe, never touching the other modules directly
    """

    def __init__(self, config: dict):
        self.config = config
        self.fetcher = Fetcher(cache_dir=config.get("cache_dir", "cache"))
        self.cleaner = Cleaner(
            max_gap_days             = config.get("max_gap_days", 3),
            zscore_outlier_threshold = config.get("outlier_thresh", 5.0)
        )
        self.builder = SpreadBuilder(
            use_log_prices = config.get("use_log_prices", True)
        )

    def run(self) -> pd.DataFrame:
        cfg = self.config

        raw = self.fetcher.fetch(cfg["tickers"], cfg["start"], cfg["end"])      # Fetch data
        clean = self.cleaner.clean(raw)                                         # Clean the dataset
        spread_df = self.builder.build(clean)

        print(f"[DataPipeline] Done.")
        print(f"    {len(spread_df)} rows.")
        print(f"    hedge ratio = {self.builder.hedge_ratio_:.4f}")

        return spread_df
