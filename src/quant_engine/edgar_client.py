"""Official SEC EDGAR point-in-time XBRL fundamentals & equity price loader.

Zero-lookahead guarantee: every fundamental fact is keyed by its SEC `filed` date
(when the public actually received the filing), NEVER by `period_end`.

Comparable-period guarantee: income, revenue and cash-flow facts are converted to
trailing twelve months (TTM). A 10-Q reports 3-month and year-to-date figures for the
same `period_end` while a 10-K reports 12 months, so raw values are not comparable.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yfinance as yf

from quant_engine.market_calendar import last_completed_session
from quant_engine.storage import DEFAULT_DB_PATH, _connect

# Today's hand-picked large caps. Only used to measure how much choosing winners in hindsight inflates a backtest: the
# strategies use `sp500_history.v4_universe_as_of`, the largest companies on each date.
HINDSIGHT_UNIVERSE: tuple[str, ...] = (
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOGL",
    "AMZN",
    "META",
    "JPM",
    "V",
    "UNH",
    "JNJ",
    "LLY",
    "XOM",
    "CVX",
    "CAT",
    "HON",
    "COST",
    "WMT",
    "PG",
    "KO",
    "HD",
)

SEC_HEADERS = {"User-Agent": "QuantAlphaEngine/1.0 (quant.research@local.dev)"}
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL_TMPL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# Ordered by priority. Companies switch tags over the years, so each concept needs its equivalents.
NET_INCOME_TAGS: tuple[str, ...] = (
    "NetIncomeLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
    "ProfitLoss",
)
EQUITY_TAGS: tuple[str, ...] = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
OCF_TAGS: tuple[str, ...] = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)
DIVIDEND_TAGS: tuple[str, ...] = ("CommonStockDividendsPerShareDeclared", "CommonStockDividendsPerShareCashPaid")
REVENUE_TAGS: tuple[str, ...] = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
)
FACT_TAGS = (*NET_INCOME_TAGS, *REVENUE_TAGS, *EQUITY_TAGS, *OCF_TAGS, *DIVIDEND_TAGS, "OperatingIncomeLoss", "Assets")
VALID_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}

# TTM ratios live in their own table so ratios cached before the TTM fix are never read again.
FUNDAMENTALS_TABLE = "sec_edgar_fundamentals_ttm"
FUNDAMENTALS_BASIS_LINE = "- **Fundamentals Basis:** `TTM` (trailing twelve months, point-in-time)"

_ANNUAL_MIN_DAYS, _ANNUAL_MAX_DAYS = 350, 380  # covers 52/53-week fiscal years
_DATE_TOLERANCE_DAYS = 10


def _http_get_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=SEC_HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def read_facts(text: str) -> dict[str, Any]:
    """The `FACT_TAGS` of a companyfacts file. The rest, hundreds of concepts per company, is never decoded."""
    found: dict[str, Any] = {}
    start = text.find('"us-gaap":')
    if start >= 0:
        decoder = json.JSONDecoder()
        for tag in FACT_TAGS:
            key = re.compile(rf'"{tag}":\s*').search(text, start)  # never inside a text value: quotes are escaped there
            if key:
                found[tag] = decoder.raw_decode(text, key.end())[0]
    return {"facts": {"us-gaap": found}}


def fetch_facts(cik: int, attempts: int = 3) -> dict[str, Any]:
    """Download companyfacts, retrying transient failures (404 means the company has none)."""
    req = urllib.request.Request(SEC_FACTS_URL_TMPL.format(cik=cik), headers=SEC_HEADERS)
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return read_facts(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404 or attempt == attempts:
                raise
        except OSError:
            if attempt == attempts:
                raise
        time.sleep(2.0 * attempt)
    raise AssertionError("unreachable")


def fetch_ticker_to_cik() -> dict[str, int]:
    """Fetch official SEC ticker -> integer CIK mapping."""
    payload = _http_get_json(SEC_TICKERS_URL)
    mapping: dict[str, int] = {}
    for entry in payload.values():
        ticker = str(entry.get("ticker", "")).upper().replace("-", ".")
        cik = entry.get("cik_str")
        if ticker and cik is not None:
            mapping[ticker] = int(cik)
    return mapping


def _extract_us_gaap_series(
    facts: dict[str, Any],
    tag_candidates: tuple[str, ...],
) -> pd.DataFrame:
    """Extract point-in-time balance-sheet USD facts, keyed by (period_end, filed_date, form).

    When several tags report the same key, the first in `tag_candidates` wins.
    Only for instant facts (assets, equity). Use `_extract_ttm_series` for income, revenue and cash flow.
    """
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    rows: list[dict[str, Any]] = []
    for tag in tag_candidates:
        node = us_gaap.get(tag)
        if not node:
            continue
        usd_items = node.get("units", {}).get("USD", [])
        for item in usd_items:
            form = item.get("form", "")
            filed = item.get("filed")
            end = item.get("end")
            val = item.get("val")
            if form not in VALID_FORMS or not filed or not end or val is None:
                continue
            rows.append(
                {
                    "period_end": end,
                    "filed_date": filed,
                    "form": form,
                    "val": float(val),
                    "tag": tag,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["period_end", "filed_date", "form", "val"])
    df = pd.DataFrame(rows)
    for col in ("period_end", "filed_date"):
        df[col] = pd.to_datetime(df[col], format="%Y-%m-%d")
    df = df.sort_values(["filed_date", "period_end"], kind="stable").drop_duplicates(
        subset=["period_end", "filed_date", "form"], keep="first"
    )
    return df[["period_end", "filed_date", "form", "val"]]


def _days(start: date, end: date) -> int:
    return (end - start).days + 1


def _near(a: date, b: date) -> bool:
    return abs((a - b).days) <= _DATE_TOLERANCE_DAYS


def _ttm_value(
    filing: dict[tuple[date, date], float],
    known: dict[tuple[date, date], float],
    end: date,
) -> float | None:
    """TTM value at `end`: the annual figure, or YTD + prior fiscal year - prior-year YTD."""
    starts = [s for s, e in filing if e == end and _days(s, e) <= _ANNUAL_MAX_DAYS]
    if not starts:
        return None
    start = min(starts)  # longest duration = year-to-date (or the full year)
    value = filing[(start, end)]
    if _days(start, end) >= _ANNUAL_MIN_DAYS:
        return value

    prior_years = [
        (s, e)
        for s, e in known
        if _ANNUAL_MIN_DAYS <= _days(s, e) <= _ANNUAL_MAX_DAYS and _near(e, start - timedelta(days=1))
    ]
    if not prior_years:
        return None
    prior_year = max(prior_years, key=lambda k: k[1])
    prior_ytd = [
        (s, e) for s, e in known if _near(s, prior_year[0]) and _near(e, end - timedelta(days=365))
    ]
    if not prior_ytd:
        return None
    prior = min(prior_ytd, key=lambda k: abs((k[1] - (end - timedelta(days=365))).days))
    return value + known[prior_year] - known[prior]


def _extract_ttm_series(facts: dict[str, Any], tag_candidates: tuple[str, ...]) -> pd.DataFrame:
    """Extract TTM USD flows keyed by (period_end, filed_date, form).

    Filings are replayed in `filed` order, so each value only uses facts public on that date. TTM is
    built within a single tag; when several tags give a value, the first in `tag_candidates` wins.
    Periods whose TTM cannot be built are omitted rather than approximated.
    """
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    best: dict[tuple[date, date, str], float] = {}
    for tag in tag_candidates:
        filings: dict[tuple[date, str], dict[tuple[date, date], float]] = defaultdict(dict)
        for item in us_gaap.get(tag, {}).get("units", {}).get("USD", []):
            form, val = item.get("form", ""), item.get("val")
            if form not in VALID_FORMS or val is None:
                continue
            if not (item.get("start") and item.get("end") and item.get("filed")):
                continue
            period = (date.fromisoformat(item["start"]), date.fromisoformat(item["end"]))
            filings[(date.fromisoformat(item["filed"]), form)][period] = float(val)

        known: dict[tuple[date, date], float] = {}
        for filed, form in sorted(filings):
            filing = filings[(filed, form)]
            known.update(filing)
            for end in {e for _, e in filing}:
                ttm = _ttm_value(filing, known, end)
                if ttm is not None:
                    best.setdefault((end, filed, form), ttm)

    df = pd.DataFrame(
        [(end, filed, form, val) for (end, filed, form), val in best.items()],
        columns=["period_end", "filed_date", "form", "val"],
    )
    df["period_end"] = pd.to_datetime(df["period_end"])
    df["filed_date"] = pd.to_datetime(df["filed_date"])
    return df.sort_values(["filed_date", "period_end", "form"]).reset_index(drop=True)


def parse_company_fundamentals(ticker: str, facts: dict[str, Any]) -> pd.DataFrame:
    """Compute strictly point-in-time ratios per SEC filing (flows are TTM)."""
    rev = _extract_ttm_series(facts, REVENUE_TAGS).rename(columns={"val": "revenues"})
    op_inc = _extract_ttm_series(facts, ("OperatingIncomeLoss",)).rename(
        columns={"val": "operating_income"}
    )
    net_inc = _extract_ttm_series(facts, NET_INCOME_TAGS).rename(
        columns={"val": "net_income"}
    )
    assets = _extract_us_gaap_series(facts, ("Assets",)).rename(columns={"val": "assets"})
    equity = _extract_us_gaap_series(facts, EQUITY_TAGS).rename(
        columns={"val": "equity"}
    )

    if assets.empty:
        return pd.DataFrame(
            columns=[
                "ticker",
                "filed_date",
                "period_end",
                "form",
                "operating_margin",
                "roa",
                "equity_ratio",
            ]
        )

    merged = assets.merge(equity, on=["period_end", "filed_date", "form"], how="outer")
    merged = merged.merge(net_inc, on=["period_end", "filed_date", "form"], how="outer")
    merged = merged.merge(op_inc, on=["period_end", "filed_date", "form"], how="outer")
    merged = merged.merge(rev, on=["period_end", "filed_date", "form"], how="outer")

    merged["operating_margin"] = merged.apply(
        lambda r: (r["operating_income"] / r["revenues"])
        if pd.notna(r["operating_income"]) and pd.notna(r["revenues"]) and r["revenues"] > 0
        else float("nan"),
        axis=1,
    )
    merged["roa"] = merged.apply(
        lambda r: (r["net_income"] / r["assets"])
        if pd.notna(r["net_income"]) and pd.notna(r["assets"]) and r["assets"] > 0
        else float("nan"),
        axis=1,
    )
    merged["equity_ratio"] = merged.apply(
        lambda r: (r["equity"] / r["assets"])
        if pd.notna(r["equity"]) and pd.notna(r["assets"]) and r["assets"] > 0
        else float("nan"),
        axis=1,
    )

    merged["ticker"] = ticker
    out = merged[
        ["ticker", "filed_date", "period_end", "form", "operating_margin", "roa", "equity_ratio"]
    ].dropna(subset=["filed_date"])
    # Keep only rows with at least one valid ratio
    out = out.dropna(how="all", subset=["operating_margin", "roa", "equity_ratio"])
    # Clip extreme one-off accounting spikes
    for col in ("operating_margin", "roa", "equity_ratio"):
        out[col] = out[col].clip(-2.0, 2.0)
    return out.sort_values(["ticker", "filed_date", "period_end"]).reset_index(drop=True)


def fetch_and_save_sec_fundamentals(tickers: Sequence[str], db_path: Path = DEFAULT_DB_PATH) -> int:
    """Download SEC EDGAR companyfacts for `tickers` and save to DuckDB."""
    print(f"[EDGAR] Fetching ticker->CIK mapping from {SEC_TICKERS_URL}...")
    cik_map = fetch_ticker_to_cik()

    def fetch(ticker: str) -> pd.DataFrame | None:
        cik = cik_map.get(ticker) or cik_map.get(ticker.replace("-", "."))
        if cik is None:
            print(f"[EDGAR] Warning: CIK not found for {ticker}, skipping.")
            return None
        try:
            return parse_company_fundamentals(ticker, fetch_facts(cik))
        except Exception as exc:
            print(f"[EDGAR] Error fetching {ticker} (CIK {cik:010d}): {exc}")
            return None
        finally:
            time.sleep(0.3)  # with 4 downloads at a time, stays under the SEC limit of 10 requests per second

    with ThreadPoolExecutor(4) as pool:
        frames = [df for df in pool.map(fetch, tickers) if df is not None]

    if not frames:
        raise RuntimeError("No SEC EDGAR fundamentals fetched.")

    full_df = pd.concat(frames, ignore_index=True)
    con = _connect(db_path)
    try:
        con.register("_tmp_fund", full_df)
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {FUNDAMENTALS_TABLE} AS
            SELECT
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(filed_date AS DATE) AS filed_date,
                CAST(period_end AS DATE) AS period_end,
                CAST(form AS VARCHAR) AS form,
                CAST(operating_margin AS DOUBLE) AS operating_margin,
                CAST(roa AS DOUBLE) AS roa,
                CAST(equity_ratio AS DOUBLE) AS equity_ratio
            FROM _tmp_fund
            ORDER BY ticker, filed_date, period_end
            """
        )
        con.unregister("_tmp_fund")
        count = int(con.execute(f"SELECT COUNT(*) FROM {FUNDAMENTALS_TABLE}").fetchone()[0])
    finally:
        con.close()
    print(f"[EDGAR] Saved {count} rows to {FUNDAMENTALS_TABLE}.")
    return count


def fetch_and_save_equity_prices(
    tickers: Sequence[str],
    start: str = "2010-01-01",
    end: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Download split/dividend-adjusted daily prices for `tickers` and save to DuckDB."""
    print(f"[PRICES] Downloading {len(tickers)} equities ({start} -> {end or 'today'}) via yfinance...")
    raw = yf.download(
        list(tickers),
        start=start,
        end=end or (last_completed_session() + pd.Timedelta(days=1)).date().isoformat(),  # no unfinished day
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("yfinance returned empty equity DataFrame.")

    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    vol = raw["Volume"] if isinstance(raw.columns, pd.MultiIndex) and "Volume" in raw.columns else None

    rows: list[pd.DataFrame] = []
    for ticker in tickers:
        if ticker not in close.columns:
            continue
        s_close = close[ticker].dropna()
        s_vol = vol[ticker].reindex(s_close.index).fillna(0.0) if vol is not None and ticker in vol.columns else 0.0
        rows.append(
            pd.DataFrame(
                {
                    "trade_date": s_close.index,
                    "ticker": ticker,
                    "adj_close": s_close.to_numpy(dtype=float),
                    "volume": s_vol.to_numpy(dtype=float) if hasattr(s_vol, "to_numpy") else float(s_vol),
                }
            )
        )

    long_df = pd.concat(rows, ignore_index=True)
    con = _connect(db_path)
    try:
        con.register("_tmp_eq_px", long_df)
        con.execute(
            """
            CREATE OR REPLACE TABLE equity_prices_daily AS
            SELECT
                CAST(trade_date AS DATE) AS trade_date,
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(adj_close AS DOUBLE) AS adj_close,
                CAST(volume AS DOUBLE) AS volume
            FROM _tmp_eq_px
            WHERE adj_close IS NOT NULL AND adj_close > 0
            ORDER BY trade_date, ticker
            """
        )
        con.unregister("_tmp_eq_px")
        count = int(con.execute("SELECT COUNT(*) FROM equity_prices_daily").fetchone()[0])
    finally:
        con.close()
    print(f"[PRICES] Saved {count} rows to equity_prices_daily.")
    return count


def load_fundamentals(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    con = _connect(db_path)
    try:
        df = con.execute(
            f"""
            SELECT ticker, filed_date, period_end, form, operating_margin, roa, equity_ratio
            FROM {FUNDAMENTALS_TABLE}
            ORDER BY ticker, filed_date, period_end
            """
        ).df()
    finally:
        con.close()
    df["filed_date"] = pd.to_datetime(df["filed_date"])
    df["period_end"] = pd.to_datetime(df["period_end"])
    return df


def load_equity_prices_wide(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    con = _connect(db_path)
    try:
        df = con.execute(
            "SELECT trade_date, ticker, adj_close FROM equity_prices_daily ORDER BY trade_date, ticker"
        ).df()
    finally:
        con.close()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.pivot(index="trade_date", columns="ticker", values="adj_close").sort_index().ffill()
