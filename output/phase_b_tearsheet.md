# Phase B Tearsheet — Quality + Momentum Equities (SEC EDGAR Point-in-Time)

- **Evaluation Window:** `2011-02-01` to `2026-12-24`
- **Transaction Costs:** `10 bps` per side, strict `t` signal → `t+1` execution
- **Phase B Turnover:** `2.91x/yr`
- **Fundamentals Basis:** `TTM` (trailing twelve months, point-in-time)

| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Combined_60_40** | 8.33% | 11.37% | 0.64 | 0.41 | -20.55% |
| **QualityMom_Stocks** | 8.88% | 15.40% | 0.54 | 0.32 | -27.90% |
| **AlphaEngine** | 7.74% | 9.97% | 0.67 | 0.47 | -16.55% |
| **SPY_BuyHold** | 13.64% | 17.12% | 0.75 | 0.40 | -33.72% |
| **Balanced_60_40** | 9.16% | 9.87% | 0.81 | 0.43 | -21.30% |

> **Universe:** the 20 largest S&P 500 companies on each date, from the index holdings filed with the SEC, so no stock is chosen in hindsight. SEC fundamentals are keyed by `filed_date` (zero look-ahead).

![Phase B Equity Curve](phase_b_equity_curve.png)
