# Institutional 4-Part Stress & Robustness Report

- **Fundamentals Basis:** `TTM` (trailing twelve months, point-in-time)

## Test 1 — Timing Luck Test (Phase A ETF V3)

| Day Offset | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 8.12% | 10.78% | 0.65 | 0.46 | -17.53% |
| 5 | 8.32% | 10.56% | 0.68 | 0.46 | -17.92% |
| 10 | 8.15% | 11.09% | 0.64 | 0.29 | -27.95% |
| 15 | 7.79% | 11.15% | 0.61 | 0.32 | -24.29% |
| **Std Dev** | **0.22%** | — | **0.030** | — | — |

## Test 2 — Transaction Cost Stress Test (Phase A ETF V3)

| Tx Cost (bps/side) | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown | Total Tx Drag |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 8.30% | 9.97% | 0.72 | 0.53 | -15.68% | 0.00% |
| 10 | 7.74% | 9.97% | 0.67 | 0.47 | -16.55% | 8.19% |
| 25 | 6.91% | 9.97% | 0.59 | 0.39 | -17.88% | 20.47% |
| 50 | 5.54% | 9.99% | 0.46 | 0.28 | -20.07% | 40.93% |

## Test 3 — Survivorship Bias Stress Test (Phase B Stocks)

Same rules, two universes: 20 large caps picked today, and the 20 largest S&P 500 companies on each date.

| Portfolio | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phase B (picked today)** | 15.09% | 15.63% | 0.88 | 0.71 | -21.10% |
| **Phase B (largest on each date)** | 8.88% | 15.40% | 0.54 | 0.32 | -27.90% |
| **Combined 60/40 (picked today)** | 10.77% | 11.42% | 0.83 | 0.60 | -17.87% |
| **Combined 60/40 (largest on each date)** | 8.33% | 11.37% | 0.64 | 0.41 | -20.55% |

- **Survivorship bias in Phase B (CAGR):** `+6.21%`
- **Survivorship bias in Combined 60/40 (CAGR):** `+2.44%`

## Test 4 — Block-Bootstrap Monte Carlo (1,000 Paths × 5 Years, 21-Day Blocks)

| Strategy | CAGR (5th / 50th / 95th) | Sharpe (5th / 50th / 95th) | MaxDD (95th Worst / 50th / 5th Best) |
| :--- | :---: | :---: | :---: |
| **AlphaEngine V3** | 0.75% / 7.76% / 14.58% | 0.12 / 0.80 / 1.48 | -23.97% / -13.39% / -8.55% |
| **SPY_BuyHold** | 0.98% / 14.24% / 25.85% | 0.15 / 0.89 / 1.57 | -40.02% / -21.27% / -12.87% |
