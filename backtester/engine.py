import numpy as np
import pandas as pd

class Backtester: 
    """
    Runs a backtest on the output of OUModelBase.generate_signals().

    PnL model(dollar-neutral spread position):
        long spread(+1)     :Long A, short hedge_ratio*Backtester
        short spread(-1)    :Short A, long hedge_ratio*B
        daily pnl = signal[t-1] * Δspread[t] * capital
    """

    def __init__(self, capital: float = 10_000, cost_per_trade: float = 0.0):
        self.capital = capital
        self.cost_per_trade = cost_per_trade
        self.results_ = None

    # PnL Calculations
    def run(self, signal_df: pd.DataFrame) -> pd.DataFrame:
        df = signal_df.copy()

        spread_ret = df['spread'].diff()
        raw_pnl = df['signal'].shift(1)*spread_ret
        trade_days = df['signal'].diff().abs() > 0
        raw_pnl    -= trade_days * self.cost_per_trade

        df['pnl'] = raw_pnl*self.capital
        df['cum_pnl'] = df['pnl'].cumsum()
        df['equity'] = self.capital + df['cum_pnl']
        df['peak'] = df['equity'].cummax()
        df['drawdown'] = (df['equity'] - df['peak']) / df['peak']

        self.results_ = df
        return df

    # Metrics
    def metrics(self) -> dict:
        self._check_run()
        df = self.results_.dropna(subset=['pnl'])
        pnl = df['pnl']
        eq = df['equity']

        n_days = len(pnl)
        total_ret = (eq.iloc[-1] - self.capital) / self.capital
        ann_ret   = (1 + total_ret) ** (252 / n_days) - 1
        ann_vol   = pnl.std() * np.sqrt(252) / self.capital
        sharpe    = ann_ret / ann_vol if ann_vol > 0 else np.nan

        downside  = pnl[pnl < 0].std() * np.sqrt(252) / self.capital
        sortino   = ann_ret / downside if downside > 0 else np.nan

        max_dd    = df['drawdown'].min()
        calmar    = ann_ret / abs(max_dd) if max_dd < 0 else np.nan

        trades    = self._extract_trades(df)
        n_trades  = len(trades)
        win_rate  = (trades['pnl'] > 0).mean() if n_trades > 0 else np.nan
        avg_pnl   = trades['pnl'].mean()        if n_trades > 0 else np.nan
        avg_dur   = trades['duration'].mean()   if n_trades > 0 else np.nan

        return {
            'total_return':  round(total_ret, 4),
            'ann_return':    round(ann_ret,   4),
            'ann_vol':       round(ann_vol,   4),
            'sharpe':        round(sharpe,    3),
            'sortino':       round(sortino,   3),
            'max_drawdown':  round(max_dd,    4),
            'calmar':        round(calmar,    3),
            'n_trades':      n_trades,
            'win_rate':      round(win_rate,  3),
            'avg_trade_pnl': round(avg_pnl,   4),
            'avg_duration':  round(avg_dur,   1),
        }

    def print_summary(self):
        m = self.metrics()
        print(f"{'Total Return':<22} {m['total_return']:>8.2%}")
        print(f"{'Ann. Return':<22} {m['ann_return']:>8.2%}")
        print(f"{'Ann. Volatility':<22} {m['ann_vol']:>8.2%}")
        print(f"{'Sharpe':<22} {m['sharpe']:>8.3f}")
        print(f"{'Sortino':<22} {m['sortino']:>8.3f}")
        print(f"{'Max Drawdown':<22} {m['max_drawdown']:>8.2%}")
        print(f"{'Calmar':<22} {m['calmar']:>8.3f}")
        print(f"{'N Trades':<22} {m['n_trades']:>8d}")
        print(f"{'Win Rate':<22} {m['win_rate']:>8.2%}")
        print(f"{'Avg Trade P&L':<22} {m['avg_trade_pnl']:>8.4f}")
        print(f"{'Avg Duration (days)':<22} {m['avg_duration']:>8.1f}")

    # Trade log
    def _extract_trades(self, df: pd.DataFrame) -> pd.DataFrame:
        trades    = []
        sig       = df['signal'].values
        pnl       = df['pnl'].values
        idx       = df.index
        in_trade  = False
        entry_i   = None
        trade_pnl = 0.0

        for t in range(1, len(sig)):
            if not in_trade and sig[t] != 0:
                in_trade, entry_i, trade_pnl = True, t, 0.0

            if in_trade:
                trade_pnl += pnl[t]
                if sig[t] == 0 or t == len(sig) - 1:
                    trades.append({
                        'entry':    idx[entry_i],
                        'exit':     idx[t],
                        'duration': t - entry_i,
                        'pnl':      trade_pnl,
                    })
                    in_trade = False

        return pd.DataFrame(trades) if trades else \
               pd.DataFrame(columns=['entry', 'exit', 'duration', 'pnl'])

    def _check_run(self):
        if self.results_ is None:
            raise RuntimeError("Call run() before metrics().")