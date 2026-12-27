# Level 1 Complete (V6) — S&P 500 Macro-Gated + Accruals + Delta-ROA Tearsheet

- **Evaluation Window:** `2017-01-31` to `2026-12-24`
- **SEC Companies in Panel:** `504`
- **Macro Brake Months:** V6=`12` (VIX/HY/Breadth) | V5=`9` (VIX only)
- **Tx Cost:** `10 bps`/side | `vol_63d <= 65%` | `max_per_sector=3` | `15%` Ledoit-Wolf Vol Target

| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SP500_V6_Level1** | 14.25% | 15.29% | 0.82 | 0.56 | -25.44% |
| **SP500_V5_EDGAR_4Factor** | 13.99% | 15.48% | 0.80 | 0.51 | -27.52% |
| **SPY_BuyHold** | 14.46% | 18.31% | 0.73 | 0.43 | -33.72% |

## Top 15 S&P 500 Companies (As of 2026-12-24)

| Ticker | Sector | V6 Score | 12m Mom % | Accruals % | Delta ROA % | 63d Vol % | Form 4 (90d) | EPS Surp % | Target Wt % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V** | Financials | 1.576 | 18.9% | 0.2% | +18.9% | 22.8% | 26 | +1.14% | 7.79% |
| **VRSN** | Information Technology | 1.460 | 31.0% | 33.4% | +1.4% | 20.7% | 27 | -2.73% | 8.55% |
| **MA** | Financials | 1.364 | 13.1% | 14.5% | +0.0% | 23.4% | 10 | +2.69% | 7.59% |
| **DGX** | Health Care | 1.231 | 54.3% | 6.8% | -4.3% | 19.4% | 20 | +4.36% | 9.15% |
| **CBOE** | Financials | 1.128 | 43.4% | 16.4% | -8.0% | 35.4% | 7 | +5.72% | 5.01% |
| **VEEV** | Health Care | 1.073 | 22.0% | 13.8% | +0.3% | 30.3% | 17 | +2.40% | 5.84% |
| **KO** | Consumer Staples | 1.053 | 42.4% | 7.8% | -8.8% | 17.5% | 8 | +3.30% | 10.00% |
| **MPC** | Energy | 1.006 | 116.5% | 14.4% | +2.4% | 43.0% | 7 | +3.56% | 4.12% |
| **VLO** | Energy | 1.006 | 100.7% | 10.4% | +6.0% | 43.3% | 1 | +12.55% | 4.10% |
| **AAPL** | Information Technology | 0.976 | 30.4% | 3.2% | +21.6% | 22.1% | 28 | +5.80% | 8.02% |
| **GILD** | Health Care | 0.956 | 45.0% | 17.0% | -9.7% | 29.7% | 20 | +16.23% | 5.98% |
| **SN** | Consumer Discretionary | 0.954 | 101.6% | -3.7% | N/A | 40.9% | 10 | +23.33% | 4.34% |
| **MSI** | Information Technology | 0.935 | 41.2% | 5.1% | -8.7% | 18.6% | 24 | +5.75% | 9.55% |
| **PSX** | Energy | 0.932 | 88.3% | 7.8% | +0.6% | 34.9% | 7 | +19.39% | 5.08% |
| **HAS** | Consumer Discretionary | 0.875 | 41.9% | 8.0% | +12.0% | 37.1% | 9 | +56.61% | 4.77% |
