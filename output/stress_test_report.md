# Institutional 4-Part Stress & Robustness Report

## Test 1 — Timing Luck Test (Phase A ETF V3)

| Day Offset | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 8.45% | 11.06% | 0.67 | 0.50 | -16.93% |
| 5 | 8.59% | 10.92% | 0.68 | 0.48 | -18.03% |
| 10 | 8.63% | 11.43% | 0.66 | 0.31 | -28.12% |
| 15 | 8.06% | 11.51% | 0.61 | 0.33 | -24.81% |
| **Std Dev** | **0.26%** | — | **0.030** | — | — |

## Test 2 — Transaction Cost Stress Test (Phase A ETF V3)

| Tx Cost (bps/side) | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown | Total Tx Drag |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 9.49% | 10.58% | 0.78 | 0.64 | -14.77% | 0.00% |
| 10 | 8.99% | 10.58% | 0.74 | 0.58 | -15.62% | 7.30% |
| 25 | 8.24% | 10.58% | 0.67 | 0.49 | -16.88% | 18.26% |
| 50 | 7.00% | 10.59% | 0.56 | 0.37 | -18.94% | 36.52% |

## Test 3 — Survivorship Bias Stress Test (Phase B Stocks: 20 vs 28 Universe)

Added fallen ex-giants: `INTC, WBA, BA, IBM, PFE, DIS, PYPL, GE`

| Portfolio | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phase B (20 stocks)** | 15.69% | 15.42% | 0.93 | 0.72 | -21.81% |
| **Phase B (28 stocks w/ fallen)** | 15.54% | 15.70% | 0.91 | 0.72 | -21.70% |
| **Combined 60/40 (20 stocks)** | 11.75% | 11.77% | 0.88 | 0.66 | -17.87% |
| **Combined 60/40 (28 stocks w/ fallen)** | 11.70% | 11.90% | 0.87 | 0.68 | -17.25% |

- **Phase B Survivorship Drag (CAGR):** `-0.15%`
- **Combined 60/40 Survivorship Drag (CAGR):** `-0.05%`

## Test 4 — Block-Bootstrap Monte Carlo (1,000 Paths × 5 Years, 21-Day Blocks)

| Strategy | CAGR (5th / 50th / 95th) | Sharpe (5th / 50th / 95th) | MaxDD (95th Worst / 50th / 5th Best) |
| :--- | :---: | :---: | :---: |
| **AlphaEngine V3** | 1.86% / 8.90% / 16.00% | 0.22 / 0.86 / 1.51 | -23.87% / -13.35% / -8.70% |
| **SPY_BuyHold** | 0.98% / 14.24% / 25.85% | 0.15 / 0.89 / 1.57 | -40.02% / -21.27% / -12.87% |
