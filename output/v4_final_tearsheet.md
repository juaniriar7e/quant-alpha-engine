# Quant Alpha Engine V4 — Final Institutional Tearsheet

- **Evaluation Window:** `2011-02-01` to `2026-12-24`
- **Stock Sleeve Model:** `EqualWeight_4Factor`, fixed. Sharpe `0.68` vs `0.67` for `Purged_Ridge_ML`
- **Portfolio Now:** last monthly signal `2026-11-30`, see `v4_portfolio.json`
- **V4 ETF Circuit Breaker Triggers:** `16`
- **Stock Universe:** the `20` largest S&P 500 companies on each date (no survivorship bias)
- **Fundamentals Basis:** `TTM` (trailing twelve months, point-in-time)

| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **V4_Combined_60_40** | 8.82% | 10.20% | 0.74 | 0.55 | -16.01% |
| **V4_ETF_Engine** | 7.74% | 9.97% | 0.67 | 0.47 | -16.55% |
| **EqualWeight_4Factor** | 10.10% | 13.27% | 0.68 | 0.46 | -21.93% |
| **Purged_Ridge_ML** | 9.99% | 13.40% | 0.67 | 0.46 | -21.93% |
| **SPY_BuyHold** | 13.64% | 17.12% | 0.75 | 0.40 | -33.72% |
| **Balanced_60_40** | 9.16% | 9.87% | 0.81 | 0.43 | -21.30% |

![V4 Final Equity Curve](v4_final_equity_curve.png)
