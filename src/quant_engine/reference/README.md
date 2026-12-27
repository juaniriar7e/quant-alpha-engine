# S&P 500 history (2016-2026)

Index membership, prices and fundamentals of every S&P 500 member since September 2016, including the companies that
were acquired, went bankrupt or were removed. Built once, on 2026-12-27, from public data:

| File | Content | Source |
| :--- | :--- | :--- |
| `sp500_members.parquet` | Members and fund weight on 35 dates | Holdings filed with the SEC by the SPDR S&P 500 ETF (CIK 884394): N-30D every six months until March 2019, then N-PORT every quarter |
| `sp500_prices.parquet` | Daily total-return prices, 697 tickers | Yahoo Finance; for 109 delisted companies, closing prices in the SEC fails-to-deliver files plus dividends from their own filings |
| `sp500_fundamentals.parquet` | Trailing-twelve-month ratios by filing date | SEC companyfacts, joining the old and new company ids after a reorganisation |
| `sp500_companies.csv` | Name, sector, SEC company id, first and last date seen | SEC; sector from the SIC code when the company is no longer in the index |

Tickers ending in `.OLD` belong to delisted companies.

## Checks

- An equal-weight portfolio of these members returned 11.90% a year, against 11.62% for RSP, the real equal-weight ETF
  (daily correlation 0.997). With today's members instead, it returns 17.33%: that gap is survivorship bias.
- SEC closing prices matched Yahoo on 99.9% of days for 60 companies that have both.
- The fund owns about 1.1% of the shares of each company, which confirms the company ids.

## Known limits

- Between two filings the list is up to six months old (three since 2019).
- Dividends of delisted companies are spread evenly over the period they cover; 28 of the 109 report none.
- Spin-offs of six delisted companies are treated as a zero return on that day.
- SVB and Signature Bank are written down to zero on the day trading stopped.
- First Republic and Signature Bank do not file with the SEC, so they have no fundamentals and are never picked.
- Prices of current members are refreshed by the app, but **new index members need a rebuild of these files**. The
  dashboard warns when the list is more than 120 days old.
