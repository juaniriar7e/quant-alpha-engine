# Quant Alpha Engine — Institutional Backtest Tearsheet (2011-02-01 → 2026-12-24)

## 1. Full-Period Performance (Net of 10 bps/side Transaction Costs, Zero Look-Ahead)

| Strategy | CAGR | Ann. Vol | Sharpe (vs SHY) | Sortino | Calmar | Max Drawdown | Monthly Win Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AlphaEngine** | 7.75% | 9.97% | **0.67** | 0.60 | 0.47 | -16.55% | 62.3% |
| **SPY_BuyHold** | 13.64% | 17.12% | **0.75** | 0.70 | 0.40 | -33.72% | 68.1% |
| **Balanced_60_40** | 9.16% | 9.87% | **0.81** | 0.76 | 0.43 | -21.30% | 69.1% |

- **Avg. Annual One-Way Turnover:** `2.58x` | **Cumulative Tx Cost Drag:** `8.18%`

## 2. Stress Regime Verification

| Regime | AlphaEngine Return (MaxDD) | SPY Return (MaxDD) | 60/40 Return (MaxDD) |
| :--- | :---: | :---: | :---: |
| **2018_Q4_Selloff** | -10.8% (-12.2%) | -13.0% (-19.4%) | -6.9% (-10.5%) |
| **2020_COVID_Crash** | -2.0% (-13.6%) | -4.9% (-33.7%) | +0.5% (-18.9%) |
| **2022_Rate_Hike_Bear** | -13.8% (-14.3%) | -18.2% (-24.5%) | -16.7% (-20.9%) |
| **2023_2026_Modern_OOS** | +53.4% (-11.8%) | +103.6% (-18.8%) | +59.7% (-10.6%) |

## 3. Parameter Robustness Grid (Anti-Overfitting Proof)

| Top K | Target Vol | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown | Turnover |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | 12% | 7.24% | 10.04% | 0.61 | 0.41 | -17.42% | 2.90x |
| 3 | 14% | 7.39% | 10.18% | 0.62 | 0.42 | -17.66% | 2.88x |
| 3 | 16% | 7.44% | 10.22% | 0.62 | 0.42 | -17.66% | 2.87x |
| 4 | 12% | 7.68% | 9.86% | 0.67 | 0.47 | -16.36% | 2.58x |
| 4 | 14% | 7.75% | 9.97% | 0.67 | 0.47 | -16.55% | 2.58x |
| 4 | 16% | 7.78% | 10.02% | 0.67 | 0.47 | -16.62% | 2.58x |
| 5 | 12% | 7.90% | 9.64% | 0.70 | 0.45 | -17.59% | 2.60x |
| 5 | 14% | 8.00% | 9.74% | 0.70 | 0.45 | -17.74% | 2.59x |
| 5 | 16% | 8.08% | 9.76% | 0.71 | 0.46 | -17.76% | 2.59x |