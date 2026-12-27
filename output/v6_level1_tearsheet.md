# Level 1 Complete (V6) — S&P 500 Macro-Gated + Accruals + Delta-ROA Tearsheet

- **Evaluation Window:** `2017-01-31` to `2026-12-24`
- **SEC Companies in Panel:** `504`
- **Macro Brake Months:** V6=`12` (VIX/HY/Breadth) | V5=`9` (VIX only)
- **HY Spread History:** starts `2023-12-26` (FRED); before that the brake uses only VIX and Breadth
- **Tx Cost:** `10 bps`/side | `vol_63d <= 65%` | `max_per_sector=3` | `15%` Ledoit-Wolf Vol Target
- **Fundamentals Basis:** `TTM` (trailing twelve months, point-in-time)

> **Survivorship Bias Caveat:** this backtest uses today's S&P 500 members (plus selected ADRs) for the whole period, so V5/V6 returns are biased upward versus `SPY_BuyHold`. With the real historical members (measured in December 2026) the same rules returned 7.51% (Sharpe 0.47) for V6 and 8.24% (0.52) for V5. V7 has no such bias.

| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SP500_V6_Level1** | 12.18% | 15.60% | 0.69 | 0.45 | -27.10% |
| **SP500_V5_EDGAR_4Factor** | 13.00% | 15.51% | 0.75 | 0.47 | -27.49% |
| **SPY_BuyHold** | 14.46% | 18.31% | 0.73 | 0.43 | -33.72% |

## Top 15 S&P 500 Companies (As of 2026-12-24)

| Ticker | Sector | V6 Score | 12m Mom % | Accruals % | Delta ROA % | 63d Vol % | Form 4 (90d) | EPS Surp % | Target Wt % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CBOE** | Financials | 1.599 | 43.4% | 10.2% | +2.4% | 35.4% | 7 | +5.72% | 4.79% |
| **V** | Financials | 1.369 | 18.9% | 0.2% | +4.8% | 22.8% | 26 | +1.14% | 7.46% |
| **VRSN** | Information Technology | 1.275 | 31.0% | 16.6% | +8.6% | 20.7% | 27 | -2.73% | 8.18% |
| **DGX** | Health Care | 1.248 | 54.3% | 4.8% | +0.6% | 19.4% | 20 | +4.36% | 8.76% |
| **MSI** | Information Technology | 1.041 | 41.2% | 3.6% | -1.4% | 18.6% | 24 | +5.75% | 9.13% |
| **LH** | Health Care | 1.008 | 50.0% | 4.3% | +0.6% | 25.0% | 12 | +2.94% | 6.78% |
| **KO** | Consumer Staples | 0.985 | 42.4% | 1.5% | +1.3% | 17.5% | 8 | +3.30% | 9.67% |
| **MPC** | Energy | 0.911 | 116.5% | 10.4% | +10.8% | 43.0% | 7 | +3.56% | 3.94% |
| **CTAS** | Industrials | 0.909 | 19.6% | 3.5% | +0.5% | 22.5% | 11 | +3.32% | 7.54% |
| **SN** | Consumer Discretionary | 0.888 | 101.6% | -2.4% | N/A | 40.9% | 10 | +23.33% | 4.15% |
| **PSX** | Energy | 0.885 | 88.3% | 2.9% | +12.7% | 34.9% | 7 | +19.39% | 4.86% |
| **HAS** | Consumer Discretionary | 0.822 | 41.9% | 5.5% | +25.0% | 37.1% | 9 | +56.61% | 4.57% |
| **TRV** | Financials | 0.806 | 38.6% | 1.6% | +1.8% | 20.7% | 13 | +23.50% | 8.19% |
| **ABBV** | Health Care | 0.804 | 35.2% | 6.6% | +5.2% | 21.3% | 4 | +1.47% | 7.96% |
| **APA** | Energy | 0.797 | 89.6% | 12.7% | +3.6% | 42.2% | 10 | +21.87% | 4.01% |
