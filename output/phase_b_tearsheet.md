# Phase B Tearsheet — Quality + Momentum Equities (SEC EDGAR Point-in-Time)

- **Evaluation Window:** `2011-02-01` to `2026-12-24`
- **Transaction Costs:** `10 bps` per side, strict `t` signal → `t+1` execution
- **Phase B Turnover:** `2.70x/yr`

| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Combined_60_40** | 11.75% | 11.77% | 0.88 | 0.66 | -17.87% |
| **QualityMom_Stocks** | 15.69% | 15.42% | 0.93 | 0.72 | -21.81% |
| **AlphaEngine** | 8.99% | 10.58% | 0.74 | 0.58 | -15.62% |
| **SPY_BuyHold** | 13.64% | 17.12% | 0.75 | 0.40 | -33.72% |
| **Balanced_60_40** | 9.16% | 9.87% | 0.81 | 0.43 | -21.30% |

> **Survivorship Bias Caveat:** Phase B evaluates today's 20 liquid cross-sector US Large Cap tickers back to 2011. While SEC EDGAR fundamentals are strictly point-in-time (keyed by `filed_date`, zero look-ahead), using a current large-cap universe introduces upward survivorship bias in the stock sleeve. By contrast, Phase A (`AlphaEngine` ETFs) is survivorship-bias-free.

![Phase B Equity Curve](phase_b_equity_curve.png)
