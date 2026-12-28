# V7 — Point-in-Time S&P 500 Momentum + Quality

- **Evaluation Window:** `2017-02-01` to `2026-12-24`
- **Pre-registered bar:** `NOT PASSED (does not beat SPY, 95% of random picks)`
- **Universe:** index members on each date, including companies that later left it (no survivorship bias)
- **Latest Membership List:** `2026-12-24` | quarterly history up to `2026-09-30` | lowest monthly data coverage `97.6%`
- **Rules:** `50` stocks, equal weight, max `10` per sector, monthly, sold below rank `75`
- **Tx Cost:** `10 bps`/side | one-way turnover `2.4x` per year
- **Fundamentals Basis:** `TTM` (trailing twelve months, point-in-time)

| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SP500_V7_PIT** | 12.98% | 17.82% | 0.67 | 0.39 | -33.69% |
| **SPY_BuyHold** | 14.47% | 18.31% | 0.73 | 0.43 | -33.72% |
| **RSP_EqualWeight_ETF** | 11.50% | 18.45% | 0.58 | 0.29 | -39.04% |
| Random picks (mean of 200) | 11.07% | 18.30% | 0.56 | 0.28 | -39.72% |

V7 has a higher Sharpe than `94%` of random portfolios built with the same rules (95th percentile: `0.67`).

> **Caveats:** momentum + quality was chosen after seeing V6 variants on overlapping years, so this is not a clean out-of-sample test. Prices of delisted companies come from SEC files and their dividends are estimated. Two banks that do not file with the SEC (First Republic, Signature) cannot be scored.

## Portfolio (As of 2026-12-24)

| Ticker | Company | Sector | Score | 12m Mom % | ROA % |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **V** | Visa Inc | Financials | 1.94 | 18.9% | 24.9% |
| **CBOE** | Cboe Global Markets Inc | Financials | 1.69 | 43.3% | 13.2% |
| **SN** | SharkNinja | Consumer Discretionary | 1.65 | 101.6% | 13.4% |
| **MA** | Mastercard Inc | Financials | 1.58 | 13.1% | 29.2% |
| **DGX** | Quest Diagnostics Inc | Health Care | 1.54 | 54.3% | 6.6% |
| **VRSN** | VeriSign Inc | Information Technology | 1.50 | 31.0% | 66.4% |
| **KO** | Coca-Cola Co/The | Consumer Staples | 1.46 | 42.4% | 13.6% |
| **CME** | CME Group Inc | Financials | 1.38 | 16.1% | 2.3% |
| **FAST** | Fastenal Co | Industrials | 1.34 | 28.0% | 25.8% |
| **VEEV** | Veeva Systems Inc | Health Care | 1.29 | 22.0% | 11.5% |
| **REGN** | Regeneron Pharmaceuticals Inc | Health Care | 1.27 | 26.3% | 10.8% |
| **LH** | Labcorp Holdings Inc | Health Care | 1.27 | 50.0% | 5.3% |
| **CTAS** | Cintas Corp | Industrials | 1.26 | 19.6% | 19.3% |
| **PSX** | Phillips 66 | Energy | 1.25 | 88.3% | 14.6% |
| **MSI** | Motorola Solutions Inc | Information Technology | 1.25 | 41.2% | 9.9% |
| **BDX** | Becton Dickinson & Co | Health Care | 1.16 | 45.8% | 2.3% |
| **GRMN** | Garmin Ltd | Consumer Discretionary | 1.14 | 40.5% | 16.8% |
| **BRK-B** | Berkshire Hathaway Inc | Financials | 1.12 | 15.3% | 5.9% |
| **SNDK** | Sandisk Corp | Information Technology | 1.11 | 154.6% | 75.3% |
| **CPAY** | Corpay Inc | Financials | 1.10 | 44.6% | 4.4% |
| **MO** | Altria Group Inc | Consumer Staples | 1.10 | 36.0% | 23.5% |
| **PG** | Procter & Gamble Co/The | Consumer Staples | 1.09 | 24.0% | 12.0% |
| **CF** | CF Industries Holdings Inc | Materials | 1.08 | 52.3% | 13.6% |
| **AWK** | American Water Works Co Inc | Utilities | 1.07 | 18.1% | 3.1% |
| **ATO** | Atmos Energy Corp | Utilities | 1.06 | 4.7% | 4.4% |
| **AMGN** | Amgen Inc | Health Care | 1.04 | 46.7% | 9.8% |
| **MU** | Micron Technology Inc | Information Technology | 1.03 | 128.2% | 47.9% |
| **NDAQ** | Nasdaq Inc | Financials | 1.03 | 9.7% | 7.6% |
| **WST** | West Pharmaceutical Services Inc | Health Care | 1.03 | 40.5% | 15.7% |
| **YUM** | Yum! Brands Inc | Consumer Discretionary | 1.00 | 9.2% | 39.3% |
| **GWW** | WW Grainger Inc | Industrials | 0.98 | 37.6% | 21.4% |
| **VLO** | Valero Energy Corp | Energy | 0.96 | 100.7% | 19.1% |
| **A** | Agilent Technologies Inc | Health Care | 0.95 | 33.6% | 10.2% |
| **EXPD** | Expeditors International of Washington Inc | Industrials | 0.93 | 31.1% | 18.0% |
| **EOG** | EOG Resources Inc | Energy | 0.89 | 45.5% | 14.5% |
| **TRV** | Travelers Cos Inc/The | Financials | 0.84 | 38.6% | 5.9% |
| **MPC** | Marathon Petroleum Corp | Energy | 0.84 | 116.5% | 14.3% |
| **TGT** | Target Corp | Consumer Staples | 0.81 | 93.2% | 7.7% |
| **NUE** | Nucor Corp | Materials | 0.81 | 53.3% | 9.4% |
| **UNP** | Union Pacific Corp | Industrials | 0.81 | 26.1% | 10.5% |
| **CVX** | Chevron Corp | Energy | 0.81 | 43.7% | 8.1% |
| **COP** | ConocoPhillips | Energy | 0.80 | 49.4% | 9.2% |
| **APA** | APA Corp | Energy | 0.79 | 89.6% | 12.1% |
| **RVTY** | Revvity Inc | Health Care | 0.77 | 57.4% | 2.2% |
| **SPG** | Simon Property Group Inc | Real Estate | 0.77 | 26.6% | 11.5% |
| **HAS** | Hasbro Inc | Consumer Discretionary | 0.74 | 41.8% | 14.9% |
| **TPL** | Texas Pacific Land Corp | Energy | 0.73 | -15.1% | 29.6% |
| **MNST** | Monster Beverage Corp | Consumer Staples | 0.72 | 8.6% | 18.2% |
| **CSX** | CSX Corp | Industrials | 0.69 | 38.1% | 7.9% |
| **LIN** | Linde PLC | Materials | 0.67 | 22.8% | 8.0% |
