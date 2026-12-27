# S&P 500 history (2016-2026)

Index membership, prices and fundamentals of every S&P 500 member since September 2016, including the companies that
were acquired, went bankrupt or were removed. Built on 2026-12-27 from public data. What happened later is added by
`index_update.py`, so these files do not need to be rebuilt:

| File | Content | Source |
| :--- | :--- | :--- |
| `sp500_members.parquet` | Members and fund weight on 35 dates | Holdings filed with the SEC by the SPDR S&P 500 ETF (CIK 884394): N-30D every six months until March 2019, then N-PORT every quarter |
| `sp500_prices.parquet` | Daily total-return prices, 697 tickers | Yahoo Finance; for 109 delisted companies, closing prices in the SEC fails-to-deliver files plus dividends from their own filings |
| `sp500_fundamentals.parquet` | Trailing-twelve-month ratios by filing date | SEC companyfacts, joining the old and new company ids after a reorganisation |
| `sp500_ids.csv` | CUSIP (ISIN for foreign companies) of each ticker, to read new holdings reports | Same filings |
| `sp500_largest_2010_2016.csv` | The 25 largest companies on 13 earlier dates, for the V4 stock universe | N-30D filings of the same ETF |
| `sp500_companies.csv` | Name, sector, SEC company id, first and last date seen | SEC; sector from the SIC code when the company is no longer in the index |

Tickers ending in `.OLD` belong to delisted companies.

## Checks

- An equal-weight portfolio of these members returned 11.90% a year, against 11.62% for RSP, the real equal-weight ETF
  (daily correlation 0.997). With today's members instead, it returns 17.33%: that gap is survivorship bias.
- SEC closing prices matched Yahoo on 99.9% of days for 60 companies that have both.
- Automatic updates: starting from files cut at September 2025, `index_update.py` rebuilt the next five quarterly lists
  with no differences, and V7 returned 12.95% a year against 12.98% with the full files.
- The fund owns about 1.1% of the shares of each company, which confirms the company ids.

## Known limits

- Between two filings the list is up to six months old (three since 2019).
- Dividends of delisted companies are spread evenly over the period they cover; 28 of the 109 report none.
- Spin-offs of six delisted companies are treated as a zero return on that day.
- SVB and Signature Bank are written down to zero on the day trading stopped.
- First Republic and Signature Bank do not file with the SEC, so they have no fundamentals and are never picked.
- A holdings report is published about 60 days after the quarter ends, so the latest list is up to five months old. The
  dashboard warns when it is more than 170 days old, which means that the automatic update is failing.
- For companies delisted after 2026-12-27, prices come from the SEC files without dividends.
- A company that joins and leaves the index between two updates is stored without a sector.
