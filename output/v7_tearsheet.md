# V7 — ETF Engine + Point-in-Time S&P 500 Stocks

- **Evaluation Window:** `2017-02-01` to `2026-12-24`
- **Portfolio:** `60%` ETF engine with risk brakes, `40%` in `50` stocks
- **Sharpe:** `0.68`, not above SPY (`0.73`), not above a plain 60/40 (`0.71`)
- **Pre-registered bar of the stock book:** `NOT PASSED (does not beat SPY, 95% of random picks)`
- **Stock Universe:** index members on each date, including companies that later left it (no survivorship bias)
- **Membership Lists:** today's members `2026-12-24` | quarterly history up to `2026-09-30` | lowest monthly data coverage `97.6%`
- **Stock Rules:** equal weight, max `10` per sector, monthly, sold below rank `75`
- **Tx Cost:** `10 bps`/side | one-way turnover of the stock book `2.4x` per year
- **ETF Circuit Breaker Triggers since 2011:** `16`
- **Fundamentals Basis:** `TTM` (trailing twelve months, point-in-time)

| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **V7** | 9.83% | 12.32% | 0.68 | 0.48 | -20.41% |
| **V7_ETF_Engine** | 7.44% | 10.28% | 0.58 | 0.45 | -16.55% |
| **V7_Stock_Book** | 12.98% | 17.82% | 0.67 | 0.39 | -33.69% |
| **SPY_BuyHold** | 14.47% | 18.31% | 0.73 | 0.43 | -33.72% |
| **Balanced_60_40** | 9.18% | 10.85% | 0.71 | 0.43 | -21.30% |
| **RSP_EqualWeight_ETF** | 11.50% | 18.45% | 0.58 | 0.29 | -39.04% |
| **Random stock books (mean of 200)** | 10.95% | 18.28% | 0.56 | 0.28 | -39.63% |

The stock book has a higher Sharpe than `94%` of random ones built with the same rules (95th percentile: `0.67`).

> **Caveats:** momentum + quality was chosen after seeing other variants on overlapping years, so this is not a clean out-of-sample test. Prices of delisted companies come from SEC files and their dividends are estimated. Two banks that do not file with the SEC (First Republic, Signature) cannot be scored.
