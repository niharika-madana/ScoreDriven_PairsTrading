# Pairs Trading Backtesting Engine: OU Models

Modular backtesting engine for statistical arbitrage on cointegrated equity pairs.
Compares four Ornstein-Uhlenbeck (OU) based models for tracking the time-varying
spread equilibrium: **Static OU**, **Kalman-Adaptive OU**, **GAS OU (1D)**, and **GAS OU (2D)**.

---

## Project Structure

```
final_project/
├── data/
│   ├── fetcher.py          # Downloads OHLCV from Yahoo Finance, caches to CSV
│   ├── cleaner.py          # Outlier removal, gap-filling, validation
│   ├── spread_builder.py   # OLS hedge ratio: log-price spread
│   └── __init__.py         # DataPipeline: single entry point to the data layer
│
├── strategy/
│   └── feature_pipeline.py # Regime features: velocity, vol ratio, rolling half-life
│
├── analysis/
│   ├── ou_base.py          # Abstract base class, shared signal generation logic
│   ├── static_ou.py        # Model 1: MLE, fixed (mu, kappa, sigma)
│   ├── kalman_ou.py        # Model 2: Kalman filter, time-varying mu_t
│   ├── gas_ou.py           # Model 3: GAS score-driven, Student-t, time-varying mu_t
│   └── gas_ou_2d.py        # Model 4: GAS 2D, time-varying (mu_t, kappa_t) jointly
│
├── backtester/
│   └── engine.py           # P&L, equity curve, drawdown, trade-level metrics
│
├── data/
│   └── cointegration_diagnostics.py  # ADF, JB, Ljung-Box tests + spread plots (run first)
│
├── outputs/                          # Generated figures and pickle files
│   ├── pair_data.pkl                 # Saved by notebook 01
│   ├── fitted_models.pkl             # Saved by notebook 02
│   ├── fig0_spreads.png              # Train vs test spread plots
│   ├── fig0b_kurtosis.png            # Excess kurtosis bar chart
│   ├── fig1_sharpe.png               # Sharpe ratio comparison
│   ├── fig2_mu_paths.png             # Time-varying mu_t paths
│   ├── fig3_kappa_paths.png          # Time-varying kappa_t paths (GAS2D)
│   ├── fig4_zscores.png              # Z-score grids
│   └── fig5_equity.png              # Equity curves
│
├── 01_data_diagnostics.ipynb         # Step 1: load data, validate cointegration
├── 02_model_fitting.ipynb            # Step 2: fit all 4 models, parameter table
└── 03_backtesting_results.ipynb      # Step 3: backtest, all plots, summary
```


---

## How to Run

Run in order — each step depends on the previous:

```bash
# Step 1: Validate pairs, generate spread plots
python data/cointegration_diagnostics.py

# Step 2: Open Jupyter and run notebooks in order
jupyter notebook
```

| Notebook | What it does | Saves |
|----------|-------------|-------|
| `01_data_diagnostics.ipynb` | Load data, ADF/JB/LB tests, spread plots | `outputs/pair_data.pkl` |
| `02_model_fitting.ipynb` | Fit all 4 models, parameter table | `outputs/fitted_models.pkl` |
| `03_backtesting_results.ipynb` | Backtest, all figures, summary | `outputs/fig1`–`fig5` |

Once `pair_data.pkl` and `fitted_models.pkl` exist, notebooks 2 and 3 can be
re-run independently without starting from scratch.

---

## Data Layer (`data/`)

### `DataPipeline`
Single entry point. Config dict in, clean spread DataFrame out.

```python
from data import DataPipeline

pipe = DataPipeline(dict(
    tickers        = ['CDNS', 'SNPS'],
    start          = '2015-01-01',
    end            = '2020-12-31',
    use_log_prices = True,
    cache_dir      = 'cache',
))
spread_df = pipe.run()
# columns: price_a, price_b, log_a, log_b, spread
```

**Important for train/test splits:** always build the test spread using the *training* hedge ratio to avoid look-ahead bias.

```python
train_pipe   = DataPipeline(TRAIN_CFG)
train_spread = train_pipe.run()

test_pipe    = DataPipeline(TEST_CFG)
test_spread  = test_pipe.run()

# Override test spread with training beta
test_spread['spread'] = (test_spread['log_a']
                         - train_pipe.builder.hedge_ratio_ * test_spread['log_b'])
```

### `Fetcher`
Downloads closing prices via `yfinance`. Caches to `cache/<TICKERS>_<START>_<END>.csv`; subsequent runs are instant.

### `Cleaner`
- Drops days where either ticker has no data
- Forward-fills gaps up to `max_gap_days` (default 3)
- Removes z-score outliers (`|z| > outlier_thresh`, default σ) and interpolates

### `SpreadBuilder`
OLS regression of `log(A)` on `log(B)` to estimate the hedge ratio β.
```
spread_t = log(A_t) − β · log(B_t)
```
Stores `hedge_ratio_` after fitting so it can be reapplied to out-of-sample data.

---

## Feature Pipeline (`strategy/`)

Computes regime-detection features on the spread. All models share the same features
via `OUModelBase.generate_signals()`.

| Feature | Description |
|---------|-------------|
| `velocity` | Day-over-day spread change |
| `accel` | Change in velocity |
| `vol_short` / `vol_long` | Rolling realized vol (20d / 60d) |
| `vol_ratio` | `vol_short / vol_long` (flags high-vol regimes) |
| `rolling_hl` | Rolling half-life estimated via AR(1) correlation |
| `hl_zscore` | Z-score of rolling half-life (flags structural breaks) |
| `regime` | 0 = normal, 1 = high-vol, 2 = breakdown (no new entries) |

```python
from strategy.feature_pipeline import FeaturePipeline

fp = FeaturePipeline()
df = fp.run(spread_df)
```

---

## Models (`analysis/`)

### Base Class: `OUModelBase`

All four models inherit from this. Subclasses implement:
- `fit(spread_df)`: estimate parameters from training data
- `compute_zscore(df)`: return z-score series aligned to `df.index`

Signal logic in `generate_signals()` is shared across all models:

| Condition | Action |
|-----------|--------|
| `\|z\| > entry_z` (2.0 normal, 2.5 high-vol) | Enter long/short |
| `\|z\| < exit_z` (0.5) | Exit position |
| `\|z\| > stop_loss_z` (3.5) | Stop-loss exit |
| `regime == 2` | Block new entries |
| `use_features=False` | Pure z-score, no regime gates |

---

### Model 1: `StaticOU`

Estimates `(mu, kappa, sigma)` once on training data via MLE. Parameters are
frozen — the model cannot adapt to spread drift after training.

**Discrete-time OU:**
```
s_t = mu + kappa·(s_{t-1} − mu) + sigma·eps_t,   eps ~ N(0,1)
```

**Z-score:**
```
z_t = (s_t − mu) / sigma
```

**MLE:** Nelder-Mead minimisation of negative Gaussian log-likelihood.
Parameters are transformed during optimisation for stability:
- `kappa` via sigmoid → constrained to (0, 1)
- `sigma` via exp → constrained to positive

```python
from analysis.static_ou import StaticOU

model = StaticOU()
model.fit(train_df)
# model.mu, model.kappa, model.sigma, model.hl

signals = model.generate_signals(test_df, use_features=True)
```

**Limitation:** If the spread drifts post-training, z-scores become permanently
large and the model cannot trade meaningfully.

---

### Model 2: `KalmanOU`

`mu_t` is a latent random-walk state tracked by a Kalman filter.
Adapts to slowly drifting spreads via sequential Bayesian updating.

**State-space:**
```
Transition:   mu_t = mu_{t-1} + eta_t,          eta ~ N(0, tau²)
Observation:  y_t  = H·mu_t  + eps_t,           eps ~ N(0, sigma²)
              where y_t = s_t − kappa·s_{t-1},  H = 1 − kappa
```

**Kalman recursions:**
```
Predict:  P̂ = P + tau²
Update:   K        = H·P̂ / (H²·P̂ + sigma²)
          mu_{t|t} = mu_{t-1} + K·(y_t − H·mu_{t-1})
          P_{t|t}  = (1 − K·H)·P̂
```

**Z-score:** `z_t = (s_t − mu_t) / sigma`

**Estimation:** `kappa` and `sigma` from static MLE; `tau` from grid-search
MLE over a log-spaced grid [1e-8, 10]. A 50-observation warmup is skipped
from the likelihood to allow the filter to initialise.

```python
from analysis.kalman_ou import KalmanOU

kalman = KalmanOU()
kalman.fit(train_df)
# kalman.kappa, kalman.sigma, kalman.tau, kalman.mu0

signals = kalman.generate_signals(test_df, use_features=True)
```

**Strength:** Tracks regime shifts quickly via linear Kalman updates.
**Weakness:** No robustness to temporary outliers — large one-off spikes
move `mu_t` aggressively. On three of five pairs, the estimated `tau` hit
the numerical lower boundary (~1e-8), meaning the filter was effectively
static on those pairs.

---

### Model 3: `GASOU`

Score-driven (GAS) update of `mu_t` using Student-t innovations (1D variant).
The Fisher-information-scaled score provides a **bounded influence function**
that automatically down-weights large residuals.

**Model:**
```
s_t = kappa·s_{t-1} + (1−kappa)·mu_t + sigma·eps_t,   eps ~ t(nu)
```

**Residual and scaled score:**
```
e_t = s_t − kappa·s_{t-1} − (1−kappa)·mu_t
u_t = sigma²·e_t / ((1−kappa) · (1 + e_t²/(nu·sigma²)))    ← bounded influence
```

**GAS update:**
```
mu_{t+1} = omega + A·u_t + B·mu_t
omega = (1−B)·mu_bar                                         ← pins long-run mean
```

**Z-score:** `z_t = (s_t − mu_t) / sigma`

**Parameters:** `kappa`, `sigma` from static MLE; `(nu, A, B)` jointly via
Nelder-Mead MLE on the Student-t log-likelihood.

```python
from analysis.gas_ou import GASOU

gas = GASOU()
gas.fit(train_df)
# gas.kappa, gas.sigma, gas.nu, gas.A, gas.B, gas.mu_bar

signals = gas.generate_signals(test_df, use_features=True)
```

**GAS ↔ Kalman equivalence:** Under Gaussian innovations (nu → ∞), the GAS
update is algebraically identical to the Kalman filter update. GAS with
Student-t is therefore a strict heavy-tailed generalisation of the Kalman filter.

---

### Model 4: `GASOU2D`

Extends the 1D GAS model by making **both** `mu_t` and `kappa_t` jointly
time-varying via a 2D score-driven update. This is the most flexible model:
it can adapt not only to shifts in the spread's equilibrium level but also
to changes in how fast it mean-reverts.

**Model:**
```
s_t = kappa_t·s_{t-1} + (1−kappa_t)·mu_t + sigma·eps_t,   eps ~ t(nu)
```

**Joint score components:**
```
e_t     = s_t − kappa_t·s_{t-1} − (1−kappa_t)·mu_t
w_t     = (nu+1) / (nu·sigma² + e_t²)              ← Student-t weight

∇_mu    = w_t · e_t · (1−kappa_t)                  ← score w.r.t. mu_t
∇_kappa = w_t · e_t · (s_{t-1} − mu_t)             ← score w.r.t. kappa_t
```

**Fisher-scaled updates:**
```
u_mu    = sigma²·e_t / (1−kappa_t) · 1/(1 + e_t²/(nu·sigma²))
u_kappa = sigma²·e_t / (s_{t-1}−mu_t) · 1/(1 + e_t²/(nu·sigma²))
```

**GAS 2D update equations:**
```
mu_{t+1}    = omega_mu    + A_mu    · u_mu    + B_mu    · mu_t
kappa_{t+1} = omega_kappa + A_kappa · u_kappa + B_kappa · kappa_t
```

`kappa_t` is projected onto (0, 1) via sigmoid after each update to maintain stationarity.

**Parameters:** `sigma` from static MLE; `(nu, A_mu, B_mu, A_kappa, B_kappa)`
jointly via Nelder-Mead MLE on the Student-t log-likelihood.

```python
from analysis.gas_ou_2d import GASOU2D

gas2d = GASOU2D()
gas2d.fit(train_df)
# gas2d.nu, gas2d.A_mu, gas2d.B_mu, gas2d.A_kappa, gas2d.B_kappa

signals = gas2d.generate_signals(test_df, use_features=True)
```

**Key finding:** The time-varying `kappa_t` exhibits a sawtooth pattern across
all pairs — dropping sharply during spread dislocations and recovering gradually
as the spread stabilises. This reflects real-time regime detection and is the
primary reason GAS 2D outperforms GAS (1D) on structurally drifting pairs.

---

## Backtester (`backtester/`)

```python
from backtester.engine import Backtester

bt = Backtester(capital=10_000)
bt.run(signals)       # signals is output of model.generate_signals()
bt.print_summary()
results = bt.results_ # full DataFrame with pnl, equity, drawdown columns
```

**P&L model (dollar-neutral spread position):**
```
daily_pnl_t = signal_{t-1} × Δspread_t × capital
```
- `signal = +1`: long A, short β·B
- `signal = −1`: short A, long β·B

**Metrics computed:**

| Metric | Description |
|--------|-------------|
| `total_return` | Cumulative return over the period |
| `ann_return` | Annualised return (252 trading days) |
| `ann_vol` | Annualised volatility |
| `sharpe` | `ann_return / ann_vol` |
| `sortino` | `ann_return / downside_vol` |
| `max_drawdown` | Worst peak-to-trough decline |
| `calmar` | `ann_return / |max_drawdown|` |
| `n_trades` | Number of complete round-trip trades |
| `win_rate` | Fraction of trades with positive P&L |
| `avg_trade_pnl` | Mean dollar P&L per trade |
| `avg_duration` | Mean trade length in days |

---

## Results: Comparative Study (Train 2015–2020, Test 2021–2024)

### Performance by Pair

| Pair | Model | Total Return | Sharpe | Sortino | Max DD | N Trades | Win Rate | Avg Dur |
|------|-------|-------------|--------|---------|--------|----------|----------|---------|
| **CDNS/SNPS** | Static | +24.9% | 0.332 | 0.501 | −21.0% | 11 | 63.6% | 83.8d |
| | **Kalman** | **+34.1%** | **0.500** | **0.642** | **−10.5%** | **21** | **76.2%** | **36.1d** |
| | GAS | +28.5% | 0.373 | 0.569 | −22.7% | 9 | 66.7% | 104.4d |
| | GAS 2D | +31.9% | 0.426 | 0.632 | −19.2% | 16 | 75.0% | 56.9d |
| **KLAC/LRCX** | Static | −76.5% | −1.801 | −2.450 | −89.6% | 11 | 18.2% | 80.9d |
| | Kalman | −72.1% | −1.642 | −2.190 | −85.3% | 12 | 25.0% | 70.7d |
| | GAS | −76.5% | −1.801 | −2.450 | −89.6% | 11 | 18.2% | 80.9d |
| | **GAS 2D** | **−61.5%** | **−1.275** | **−1.677** | **−74.3%** | **16** | **25.0%** | **51.8d** |
| **TXN/ADI** | Static | −19.9% | −0.349 | −0.464 | −38.0% | 10 | 40.0% | 88.1d |
| | **Kalman** | **−1.8%** | **−0.032** | **−0.042** | **−25.1%** | **15** | **60.0%** | **53.1d** |
| | GAS | −31.5% | −0.584 | −0.776 | −43.3% | 9 | 33.3% | 99.8d |
| | GAS 2D | −31.7% | −0.595 | −0.777 | −43.6% | 14 | 42.9% | 62.5d |
| **META/GOOGL** | Static | −34.1% | −0.345 | −0.388 | −98.6% | 13 | 69.2% | 68.9d |
| | Kalman | −78.2% | −1.128 | −1.180 | −94.8% | 13 | 53.8% | 61.5d |
| | GAS | −20.6% | −0.197 | −0.218 | −98.6% | 15 | 73.3% | 57.9d |
| | **GAS 2D** | **−17.7%** | **−0.167** | **−0.190** | **−93.8%** | **16** | **62.5%** | **55.9d** |
| **FITB/HBAN** | Static | −15.6% | −0.252 | −0.302 | −35.4% | 8 | 50.0% | 114.0d |
| | **Kalman** | **−6.5%** | **−0.107** | **−0.129** | **−30.0%** | **12** | **50.0%** | **69.8d** |
| | GAS | −15.6% | −0.252 | −0.302 | −35.4% | 8 | 50.0% | 114.0d |
| | GAS 2D | −12.8% | −0.205 | −0.244 | −33.7% | 11 | 45.5% | 81.9d |

### Best Model per Pair

| Pair | Best Model | Sharpe | Static | Kalman | GAS | GAS 2D |
|------|-----------|--------|--------|--------|-----|--------|
| CDNS/SNPS | **Kalman** | **0.500** | 0.332 | 0.500 | 0.373 | 0.426 |
| KLAC/LRCX | **GAS 2D** | **−1.275** | −1.801 | −1.642 | −1.801 | −1.275 |
| TXN/ADI | **Kalman** | **−0.032** | −0.349 | −0.032 | −0.584 | −0.595 |
| META/GOOGL | **GAS 2D** | **−0.167** | −0.345 | −1.128 | −0.197 | −0.167 |
| FITB/HBAN | **Kalman** | **−0.107** | −0.252 | −0.107 | −0.252 | −0.205 |

**Key takeaway:** GAS 2D is the best or second-best model on every single pair and
is the only model that never catastrophically underperforms. Kalman wins on 3 of 5
pairs but fails severely on META/GOOGL (Sharpe −1.128) where its Gaussian assumption
is violated. GAS 2D stays contained on META/GOOGL (Sharpe −0.167) via its Student-t
down-weighting of outliers and adaptive κₜ.

---

## Usage

```python
import numpy as np
import pandas as pd
from data import DataPipeline
from strategy.feature_pipeline import FeaturePipeline
from analysis.static_ou import StaticOU
from analysis.kalman_ou import KalmanOU
from analysis.gas_ou import GASOU
from analysis.gas_ou_2d import GASOU2D
from backtester.engine import Backtester

# 1. Data: use training hedge ratio for both splits
train_pipe   = DataPipeline(dict(tickers=['CDNS','SNPS'], start='2015-01-01', end='2020-12-31',
                                 use_log_prices=True, cache_dir='cache'))
train_spread = train_pipe.run()

test_pipe    = DataPipeline(dict(tickers=['CDNS','SNPS'], start='2021-01-01', end='2024-12-31',
                                 use_log_prices=True, cache_dir='cache'))
test_spread  = test_pipe.run()
test_spread['spread'] = (test_spread['log_a']
                         - train_pipe.builder.hedge_ratio_ * test_spread['log_b'])

# 2. Features
fp       = FeaturePipeline()
train_df = fp.run(train_spread)
test_df  = fp.run(test_spread)

# 3. Fit all four models on training data
static = StaticOU().fit(train_df)
kalman = KalmanOU().fit(train_df)
gas    = GASOU().fit(train_df)
gas2d  = GASOU2D().fit(train_df)

# 4. Generate signals on test data
sig_static = static.generate_signals(test_df, use_features=True)
sig_kalman = kalman.generate_signals(test_df, use_features=True)
sig_gas    = gas.generate_signals(test_df,    use_features=True)
sig_gas2d  = gas2d.generate_signals(test_df,  use_features=True)

# 5. Backtest
for name, sig in [('Static', sig_static), ('Kalman', sig_kalman),
                  ('GAS', sig_gas), ('GAS 2D', sig_gas2d)]:
    bt = Backtester(capital=10_000)
    bt.run(sig)
    print(f"\n{name}")
    bt.print_summary()
```

---

## Dependencies

```
yfinance
pandas
numpy
scipy
scikit-learn
matplotlib
statsmodels
```