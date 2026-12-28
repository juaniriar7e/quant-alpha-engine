"""Point-in-time market (ETF adjusted prices) and official FRED macro data ingestion."""

from __future__ import annotations

import io
import time
from collections.abc import Sequence
from pathlib import Path

import httpx
import pandas as pd
import yfinance as yf

from quant_engine.market_calendar import last_completed_session
from quant_engine.schemas import FRED_SERIES, FULL_UNIVERSE
from quant_engine.storage import DEFAULT_DB_PATH, save_macro_to_duckdb, save_prices_to_duckdb

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def download_yahoo(
    tickers: Sequence[str], start: str, end: str | None = None, attempts: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split- and dividend-adjusted closes, and volumes, as dates x tickers. Tickers without prices are left out.

    Yahoo sometimes skips a few tickers of a batch, mostly on shared servers, so those are requested again. No price of
    an unfinished day is returned.
    """
    end = end or (last_completed_session() + pd.Timedelta(days=1)).date().isoformat()
    closes: list[pd.DataFrame] = []
    volumes: list[pd.DataFrame] = []
    missing = list(tickers)
    for attempt in range(attempts):
        if attempt:
            print(f"[YAHOO] No prices for {', '.join(missing[:10])} ({len(missing)} in total); trying again.")
            time.sleep(4.0 * attempt)
        raw = yf.download(missing, start=start, end=end, auto_adjust=True, progress=False, threads=4 if attempt else True)
        if not raw.empty:
            close = raw["Close"].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
            closes.append(close)
            volumes.append(raw["Volume"].reindex(columns=close.columns))
            missing = [t for t in missing if t not in close.columns]
        if not missing:
            break
    if not closes:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(closes, axis=1).sort_index(), pd.concat(volumes, axis=1).sort_index()


def yahoo_rows(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """The result of `download_yahoo` as rows of trade_date, ticker, adj_close, volume."""
    frames = [
        pd.DataFrame(
            {
                "trade_date": prices.index,
                "ticker": ticker,
                "adj_close": prices.to_numpy(dtype=float),
                "volume": pd.to_numeric(volume[ticker], errors="coerce").reindex(prices.index).fillna(0.0).to_numpy(dtype=float),
            }
        )
        for ticker, prices in ((t, close[t].dropna()) for t in close.columns)
    ]
    return pd.concat(frames, ignore_index=True)


def fetch_etf_prices(
    tickers: tuple[str, ...] = FULL_UNIVERSE,
    start_date: str = "2010-01-01",
) -> pd.DataFrame:
    """Download split- and dividend-adjusted daily ETF prices via yfinance."""
    close, volume = download_yahoo(tickers, start_date)
    if close.empty:
        raise RuntimeError("Yahoo returned no ETF prices; try again later.")
    prices = yahoo_rows(close[[t for t in tickers if t in close.columns]], volume)
    missing = sorted(set(tickers) - set(prices["ticker"]))
    if missing:
        raise RuntimeError(f"Yahoo returned no prices for {', '.join(missing)}, so the stored prices were kept; try again later.")
    return prices


def fetch_fred_series(
    series_ids: tuple[str, ...] = tuple(FRED_SERIES.keys()),
    start_date: str = "2010-01-01",
    timeout: float = 15.0,
) -> pd.DataFrame:
    """Fetch official FRED macro series via public CSV endpoint (no API key required)."""
    frames: list[pd.DataFrame] = []
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for sid in series_ids:
            try:
                resp = client.get(FRED_CSV_URL.format(series_id=sid))
                resp.raise_for_status()
                df = pd.read_csv(io.StringIO(resp.text))
                date_col = df.columns[0]
                val_col = df.columns[1]
                df = df.rename(columns={date_col: "obs_date", val_col: "value"})
                df["obs_date"] = pd.to_datetime(df["obs_date"], errors="coerce")
                df["value"] = pd.to_numeric(df["value"], errors="coerce")
                df = df.dropna(subset=["obs_date", "value"])
                df = df[df["obs_date"] >= pd.Timestamp(start_date)]
                df["series_id"] = sid
                frames.append(df[["obs_date", "series_id", "value"]])
            except Exception as exc:
                print(f"[WARN] Could not fetch FRED series {sid}: {exc}")

    if not frames:
        return pd.DataFrame(columns=["obs_date", "series_id", "value"])
    return pd.concat(frames, ignore_index=True)


def ingest_all_market_data(
    start_date: str = "2010-01-01",
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Fetch ETF prices + FRED macro series and persist to DuckDB."""
    prices_df = fetch_etf_prices(start_date=start_date)
    macro_df = fetch_fred_series(start_date=start_date)
    n_prices = save_prices_to_duckdb(prices_df, db_path=db_path)
    n_macro = save_macro_to_duckdb(macro_df, db_path=db_path) if not macro_df.empty else 0
    return {"price_rows": n_prices, "macro_rows": n_macro}


if __name__ == "__main__":
    summary = ingest_all_market_data()
    print(f"Ingestion complete: {summary}")
