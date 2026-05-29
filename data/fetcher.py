import yfinance as yf
import pandas as pd
from pathlib import Path

class Fetcher:
    """
    Responsible for getting raw OHLCV data
    """

    def __init__(self, cache_dir: str = "cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok = True)
    
    def fetch(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        cache_file = self.cache_dir / f"{'_'.join(sorted(tickers))}_{start}_{end}.csv"

        if cache_file.exists():
            print(f"[Fetcher] Cache hit:{cache_file.name}")
            return pd.read_csv(cache_file, index_col = 0, parse_dates = True)

        print(f"[Fetcher] Downloading {tickers}...")
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

        # Grab only the close prices
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw['Close']
        else:
            prices = raw['Close'].rename(columns = {"Close":tickers[0]})

        # Validate(raise value error) if the ticker came back empty from yfinance
        for t in tickers:
            if t not in prices.columns or prices[t].isna().all():
                raise ValueError(f"[Fetcher] No data found for ticker{t}")
        
        # Save the file to cache
        prices.to_csv(cache_file)
        
        return prices


