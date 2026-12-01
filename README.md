# EUR/USD hourly diagnostics and an honest strategy backtest

Two self-contained Python scripts that measure the statistical signature of an EUR/USD
hourly series and then test two intraday strategies against it — including the multiple-testing
correction that decides whether the result means anything.

Coursework portfolio, *High Frequency Finance and Algorithmic Trading*, Aarhus BSS Summer
University 2026. Author: Dogukan Erdogan, cand.merc. Management Accounting & Control,
Aarhus University.

**The headline result is negative, and it is reported as such.** See [Part 2](#part-2--strategy-backtest-backtest_finalpy).

## Data

13,844 hourly OHLC bars, 3 May 2024 to 28 July 2026, exported from FxPro cTrader.

The export itself is **not redistributed here** — it is a broker's data, not mine to publish.
Both scripts read `EURUSD-Hour.csv` from their own directory; supply an equivalent hourly
export with `Date`, `Time`, `Open`, `High`, `Low`, `Close` columns to reproduce the numbers.
The committed `results*.json`, figures and trade logs are the output of the runs described below.

## Part 1 — diagnostics (`analysis_final.py`)

Data quality comes first, because the weekly market closure is not a return. 121 session gaps
are separated from 13,722 genuine one-hour returns throughout; the server clock is identified
from the closure pattern rather than assumed. Zero duplicate timestamps, zero zero-range bars,
0.7 % unchanged closes, largest closure gap 108.9 bp.

| What | Result |
|---|---|
| Annualised volatility across sampling intervals, 457 identical 24h windows | 6.64 – 6.99 %, bootstrap SE ≈ 0.2 |
| Effective spread, Roll (1984) | 2.23 bp |
| Effective spread, Corwin–Schultz (2012) | median 1.63 bp |
| First-order autocorrelation | −0.016 |
| Variance ratios, q = 2 → 24 | 0.984 → 0.950 (Chow–Denning p = 0.449) |
| Volatility clustering, ACF of \|r\| | 0.215 (lag 1), 0.162 (lag 24), 0.132 (lag 120) |
| ARCH-LM, 12 lags | 322.6 |
| Excess kurtosis, 1h → 24h | 17.9 → 6.0 |
| Hill tail index, k = 50 → 1500 | 4.11 → 2.39 |
| Long memory, GPH / local Whittle | 0.35 – 0.49 / 0.335 – 0.471 |
| Intraday seasonality, mean \|r\| | peak 9.69 bp at 14:00 UTC, trough 2.56 bp at 21:00 |

Returns are close to a random walk while their absolute values are strongly dependent — the
standard pairing. Two numbers are deliberately reported as ranges rather than point estimates:
the Hill index is threshold-dependent and the long-memory estimates are bandwidth-dependent,
so a single figure would overstate the precision.

## Part 2 — strategy backtest (`backtest_final.py`)

Chronological simulation of two intraday strategies on the same series. 9,315 bars in the design
sample, 4,529 held out, split at 1 November 2025, across 122 contiguous trading segments.
Event counts follow a power law in the directional-change threshold (exponent −1.134, R² = 0.985),
and overshoot ratios fall from 2.18 to 1.11 as the threshold widens from 0.05 % to 0.50 %.

The simulation includes an execution model with commission, the full parameter grid for both
strategies (6 and 9 specifications), a day-block bootstrap, and a time-matched random-direction
benchmark — so a result has to beat a coin flip that trades at the same moments.

**The conclusion:** the selected rule reached a Sharpe ratio of 0.99. With nine specifications
searched over 308 trading days, the expected maximum Sharpe under *no skill* is 1.34. The
deflated Sharpe ratio (Bailey & López de Prado, 2014) is therefore **0.34** — the strategy was
never significant, and the in-sample profit is consistent with search over a parameter grid.

A separate live-replay run of a directional-change pullback bot in cTrader reached a t-test
p-value of 0.41 on 14 trades: no evidence against the strategy in that window, and no evidence
for it either.

## How to run

```
pip install -r requirements.txt
# place an hourly EUR/USD export named EURUSD-Hour.csv next to the scripts
python analysis_final.py    # writes results_part1.json, figure1.png, figure2.png
python backtest_final.py    # writes results.json, trades_A.csv, trades_B.csv
```

## Files

| File | Contents |
|---|---|
| `analysis_final.py` | Part 1 diagnostics, 252 lines |
| `backtest_final.py` | Part 2 simulation, 257 lines |
| `results_part1.json` | every figure quoted in Part 1 |
| `results.json` | every figure quoted in Part 2 |
| `figure1.png`, `figure2.png` | volatility signature, intraday profile, Hill and scaling plots |
| `trades_A.csv`, `trades_B.csv` | trade logs, 309 and 460 rows |

Built with pandas, NumPy, SciPy, statsmodels and matplotlib.

## Not in this repository

The broker export, the course material, and the papers cited in the written answers. The
written portfolio itself was submitted for examination and is not published here.
