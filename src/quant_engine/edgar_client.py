"""Official SEC EDGAR point-in-time XBRL fundamentals & equity price loader.

Zero-lookahead guarantee: every fundamental fact is keyed by its SEC `filed` date
(when the public actually received the filing), NEVER by `period_end`.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yfinance as yf

from quant_engine.storage import DEFAULT_DB_PATH, _connect

EQUITY_UNIVERSE: tuple[str, ...] = (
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

REVENUE_TAGS: tuple[str, ...] = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "Revenues",
)
VALID_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}


def _http_get_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=SEC_HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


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
    """Extract USD facts across candidate US-GAAP tags, keyed by (period_end, filed_date, form)."""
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
                    "period_end": pd.to_datetime(end),
                    "filed_date": pd.to_datetime(filed),
                    "form": form,
                    "val": float(val),
                    "tag": tag,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["period_end", "filed_date", "form", "val"])
    df = pd.DataFrame(rows)
    # Keep latest filed entry if duplicated for same (period_end, filed_date, form)
    df = df.sort_values(["filed_date", "period_end"]).drop_duplicates(
        subset=["period_end", "filed_date", "form"], keep="last"
    )
    return df[["period_end", "filed_date", "form", "val"]]


def parse_company_fundamentals(ticker: str, facts: dict[str, Any]) -> pd.DataFrame:
    """Compute strictly point-in-time ratios per SEC filing."""
    rev = _extract_us_gaap_series(facts, REVENUE_TAGS).rename(columns={"val": "revenues"})
    op_inc = _extract_us_gaap_series(facts, ("OperatingIncomeLoss",)).rename(
        columns={"val": "operating_income"}
    )
    net_inc = _extract_us_gaap_series(facts, ("NetIncomeLoss",)).rename(
        columns={"val": "net_income"}
    )
    assets = _extract_us_gaap_series(facts, ("Assets",)).rename(columns={"val": "assets"})
    equity = _extract_us_gaap_series(facts, ("StockholdersEquity",)).rename(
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


def fetch_and_save_sec_fundamentals(
    tickers: tuple[str, ...] = EQUITY_UNIVERSE,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Download SEC EDGAR companyfacts for `tickers` and save to DuckDB."""
    print(f"[EDGAR] Fetching ticker->CIK mapping from {SEC_TICKERS_URL}...")
    cik_map = fetch_ticker_to_cik()
    frames: list[pd.DataFrame] = []

    for ticker in tickers:
        cik = cik_map.get(ticker)
        if cik is None:
            print(f"[EDGAR] Warning: CIK not found for {ticker}, skipping.")
            continue
        url = SEC_FACTS_URL_TMPL.format(cik=cik)
        try:
            facts = _http_get_json(url)
            df = parse_company_fundamentals(ticker, facts)
            frames.append(df)
            print(f"[EDGAR] {ticker} (CIK {cik:010d}): {len(df)} filing rows")
        except Exception as exc:
            print(f"[EDGAR] Error fetching {ticker} ({url}): {exc}")
        time.sleep(0.15)

    if not frames:
        raise RuntimeError("No SEC EDGAR fundamentals fetched.")

    full_df = pd.concat(frames, ignore_index=True)
    con = _connect(db_path)
    try:
        con.register("_tmp_fund", full_df)
        con.execute(
            """
            CREATE OR REPLACE TABLE sec_edgar_fundamentals AS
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
        count = int(con.execute("SELECT COUNT(*) FROM sec_edgar_fundamentals").fetchone()[0])
    finally:
        con.close()
    print(f"[EDGAR] Saved {count} rows to sec_edgar_fundamentals.")
    return count


def fetch_and_save_equity_prices(
    tickers: tuple[str, ...] = EQUITY_UNIVERSE,
    start: str = "2010-01-01",
    end: str = "2026-12-31",
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Download split/dividend-adjusted daily prices for EQUITY_UNIVERSE and save to DuckDB."""
    print(f"[PRICES] Downloading {len(tickers)} equities ({start} -> {end}) via yfinance...")
    raw = yf.download(
        list(tickers),
        start=start,
        end=end,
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
            """
            SELECT ticker, filed_date, period_end, form, operating_margin, roa, equity_ratio
            FROM sec_edgar_fundamentals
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


def main() -> None:
    fetch_and_save_sec_fundamentals()
    fetch_and_save_equity_prices()


if __name__ == "__main__":
    main()
