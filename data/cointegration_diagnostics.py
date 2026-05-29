"""
cointegration_diagnostics.py
-------------------------------------------------------------------------------
Standalone script for cointegration testing and residual diagnostics on the
five selected pairs.

Run from the project root:
    python data/cointegration_diagnostics.py

Outputs
-------
- Printed diagnostics table (ADF, half-life, kurtosis, JB, Ljung-Box)
- outputs/fig0_spreads.png      — train vs test spread with μ ± σ bands
- outputs/fig0b_kurtosis.png    — excess kurtosis bar chart per pair

These figures are referenced in the paper's Data section and directly
motivate the use of Student-t GAS over Gaussian alternatives.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox

# Add project root to path so imports work when called from anywhere
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.makedirs(os.path.join(PROJECT_ROOT, "outputs"), exist_ok=True)
from data import DataPipeline



# -- Configuration ----------------------------------------------------------------

PAIRS = [
    ('CDNS', 'SNPS'),
    ('KLAC', 'LRCX'),
    ('TXN',  'ADI'),
    ('META', 'GOOGL'),
    ('FITB', 'HBAN'),
]

TRAIN_START = '2015-01-01'
TRAIN_END   = '2020-12-31'
TEST_START  = '2021-01-01'
TEST_END    = '2024-12-31'

# -- Step 1: Load Data ----------------------------------------------------------------

print("Loading data...")
print(f"{'Pair':<14} {'Beta':>8} {'Train rows':>12} {'Test rows':>12}")
print('-' * 50)

pair_data = {}

for (a, b) in PAIRS:
    train_cfg = dict(tickers=[a, b], start=TRAIN_START, end=TRAIN_END,
                     use_log_prices=True, cache_dir=os.path.join(PROJECT_ROOT, 'cache'))
    test_cfg  = dict(tickers=[a, b], start=TEST_START,  end=TEST_END,
                     use_log_prices=True, cache_dir=os.path.join(PROJECT_ROOT, 'cache'))

    train_pipe   = DataPipeline(train_cfg)
    train_spread = train_pipe.run()

    test_pipe    = DataPipeline(test_cfg)
    test_spread  = test_pipe.run()

    # Reuse training hedge ratio for test spread — no look-ahead bias
    beta = train_pipe.builder.hedge_ratio_
    test_spread['spread'] = test_spread['log_a'] - beta * test_spread['log_b']

    pair_data[(a, b)] = {
        'train': train_spread,
        'test':  test_spread,
        'beta':  beta,
    }

    print(f"{a}/{b:<10} {beta:>8.4f} {len(train_spread):>12} {len(test_spread):>12}")

# -- Step 2: Cointegration & Residual Diagnostics ----------------------------------------------------------------

print("\n\nCointegration & Residual Diagnostics (Training Period 2015–2020)")
print("=" * 100)

diag_rows = []

for (a, b) in PAIRS:
    s = pair_data[(a, b)]['train']['spread'].dropna().values

    # ADF test on the spread
    adf_stat, adf_p, _, _, adf_cv, _ = adfuller(s, regression='c', autolag='AIC')

    # Half-life via AR(1) autocorrelation
    phi = np.clip(np.corrcoef(s[1:], s[:-1])[0, 1], 0.001, 0.999)
    hl  = -np.log(2) / np.log(abs(phi))

    # AR(1) residuals for diagnostic tests
    mu_hat  = s.mean()
    phi_hat = np.corrcoef(s[1:], s[:-1])[0, 1]
    pred    = mu_hat + phi_hat * (s[:-1] - mu_hat)
    resid   = s[1:] - pred
    sresid  = resid / resid.std()   # standardised residuals

    # Ljung-Box: tests for leftover autocorrelation (lag=10)
    # H0: no autocorrelation. Want p > 0.05 (AR(1) captured the structure)
    lb_p = float(
        acorr_ljungbox(sresid, lags=[10], return_df=True)['lb_pvalue'].iloc[0]
    )

    # Jarque-Bera: tests Gaussianity of residuals
    # H0: residuals are normal. p < 0.05 → reject → fat tails → motivates Student-t GAS
    jb_stat, jb_p = stats.jarque_bera(sresid)

    # Excess kurtosis (0 = Gaussian, >0 = fat-tailed)
    kurt = float(stats.kurtosis(sresid))

    diag_rows.append({
        'Pair':         f'{a}/{b}',
        'β':            round(pair_data[(a, b)]['beta'], 4),
        'ADF stat':     round(adf_stat, 4),
        'ADF p':        round(adf_p, 4),
        'ADF 5% CV':    round(adf_cv['5%'], 4),
        'Cointegrated': 'Yes ✓' if adf_p < 0.05 else 'No ✗',
        'Half-life (d)':round(hl, 1),
        'Ex. Kurtosis': round(kurt, 3),
        'JB p-val':     round(jb_p, 4),
        'Fat tails':    'Yes ✓' if jb_p < 0.05 else 'No',
        'LB p-val':     round(lb_p, 4),
        'Resid autocorr': 'Yes ✗' if lb_p < 0.05 else 'No ✓',
    })

diag_df = pd.DataFrame(diag_rows).set_index('Pair')
print(diag_df.to_string())

# Summary counts
n_coint   = (diag_df['Cointegrated'] == 'Yes ✓').sum()
n_fattail = (diag_df['Fat tails']    == 'Yes ✓').sum()
n_autocorr= (diag_df['Resid autocorr'] == 'No ✓').sum()

print(f"\nSummary:")
print(f"  Cointegrated pairs  : {n_coint}/{len(PAIRS)}")
print(f"  Fat-tailed residuals: {n_fattail}/{len(PAIRS)}  "
      f"← motivates Student-t GAS over Gaussian")
print(f"  Clean autocorrelation: {n_autocorr}/{len(PAIRS)}  "
      f"← AR(1) sufficient for spread structure")

# -- Step 3: Spread Plot — Train vs Test ----------------------------------------------------------------

fig, axes = plt.subplots(len(PAIRS), 2, figsize=(16, 3.5 * len(PAIRS)))

for i, (a, b) in enumerate(PAIRS):
    train_df = pair_data[(a, b)]['train']
    test_df  = pair_data[(a, b)]['test']
    mu       = train_df['spread'].mean()
    sd       = train_df['spread'].std()
    beta     = pair_data[(a, b)]['beta']

    for j, (df, title, col) in enumerate([
        (train_df, f'{a}/{b} — Train 2015–2020', 'steelblue'),
        (test_df,  f'{a}/{b} — Test  2021–2024', 'seagreen'),
    ]):
        ax = axes[i, j]
        ax.plot(df.index, df['spread'], color=col, lw=0.8)
        ax.axhline(mu,        color='red',    lw=1.6, ls='--',
                   label=f'μ = {mu:.3f}')
        ax.axhline(mu + sd,   color='orange', lw=1.0, ls=':',
                   label=f'±1σ = {sd:.3f}')
        ax.axhline(mu - sd,   color='orange', lw=1.0, ls=':')
        ax.axhline(mu + 2*sd, color='orange', lw=0.6, ls=':', alpha=0.5)
        ax.axhline(mu - 2*sd, color='orange', lw=0.6, ls=':', alpha=0.5)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel('Log spread', fontsize=8)
        ax.legend(fontsize=7, loc='upper right')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.tick_params(labelsize=7)

plt.suptitle(
    'Spread Series: Train vs Test — All Pairs\n'
    'Red dashed = training μ  |  Orange dotted = ±1σ, ±2σ  |  '
    'Bands computed on training data only',
    fontsize=12, fontweight='bold'
)
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, 'outputs', 'fig0_spreads.png'), dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved: {os.path.join(PROJECT_ROOT, 'outputs', 'fig0_spreads.png')}")

# -- Step 4: Kurtosis Bar Chart ----------------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 4))

pair_labels = [f'{a}/{b}' for (a, b) in PAIRS]
kurts       = [diag_df.loc[f'{a}/{b}', 'Ex. Kurtosis'] for (a, b) in PAIRS]
bar_colors  = ['crimson' if k > 1 else 'steelblue' for k in kurts]

bars = ax.bar(pair_labels, kurts, color=bar_colors, alpha=0.85, edgecolor='white', width=0.5)
ax.axhline(0, color='black', lw=0.8, ls='--', label='Gaussian benchmark (excess kurt = 0)')
ax.axhline(1, color='gray',  lw=0.8, ls=':',  label='Threshold (kurt > 1 = fat-tailed)')

# Annotate bars
for bar, k in zip(bars, kurts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
            f'{k:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_ylabel('Excess Kurtosis')
ax.set_title(
    'Excess Kurtosis of AR(1) Residuals — Training Period 2015–2020\n'
    'Red = fat-tailed (JB p < 0.05) → motivates Student-t GAS over Gaussian Kalman',
    fontsize=11
)
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, 'outputs', 'fig0b_kurtosis.png'), dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved: {os.path.join(PROJECT_ROOT, 'outputs', 'fig0b_kurtosis.png')}")

print("\nDone. Run comparative_study.ipynb for full model comparison.")