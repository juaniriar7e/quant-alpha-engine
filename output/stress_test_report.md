# V7 — Stress & Robustness Report

- **Fundamentals Basis:** `TTM` (trailing twelve months, point-in-time)

## Test 1 — Timing Luck (ETF engine, 60% of V7, since 2011)

| Day Offset | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 8.12% | 10.78% | 0.65 | 0.46 | -17.53% |
| 5 | 8.32% | 10.56% | 0.68 | 0.46 | -17.92% |
| 10 | 8.15% | 11.09% | 0.64 | 0.29 | -27.95% |
| 15 | 7.79% | 11.15% | 0.61 | 0.32 | -24.29% |
| **Std Dev** | **0.22%** | — | **0.030** | — | — |

## Test 2 — Transaction Costs (ETF engine, 60% of V7, since 2011)

| Tx Cost (bps/side) | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown | Total Tx Drag |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 8.30% | 9.97% | 0.72 | 0.53 | -15.68% | 0.00% |
| 10 | 7.74% | 9.97% | 0.67 | 0.47 | -16.55% | 8.19% |
| 25 | 6.91% | 9.97% | 0.59 | 0.39 | -17.88% | 20.47% |
| 50 | 5.54% | 9.99% | 0.46 | 0.28 | -20.07% | 40.93% |

## Test 3 — Block-Bootstrap Monte Carlo (1,000 Paths × 5 Years, 21-Day Blocks, data since 2017)

| Strategy | CAGR (5th / 50th / 95th) | Sharpe (5th / 50th / 95th) | MaxDD (95th Worst / 50th / 5th Best) |
| :--- | :---: | :---: | :---: |
| **V7** | 0.26% / 9.63% / 18.20% | 0.09 / 0.80 / 1.52 | -31.76% / -17.28% / -10.68% |
| **SPY_BuyHold** | -0.18% / 14.52% / 27.80% | 0.10 / 0.83 / 1.57 | -44.86% / -25.14% / -13.72% |
| **Balanced_60_40** | 0.62% / 8.96% / 16.99% | 0.11 / 0.85 / 1.61 | -28.26% / -15.97% / -8.78% |
