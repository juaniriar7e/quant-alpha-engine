"""Point-in-time market (ETF adjusted prices) and official FRED macro data ingestion."""

from __future__ import annotations

import io
from pathlib import Path

import httpx
import pandas as pd
import yfinance as yf

from quant_engine.market_calendar import last_completed_session
from quant_engine.schemas import FRED_SERIES, FULL_UNIVERSE
from quant_engine.storage import DEFAULT_DB_PATH, save_macro_to_duckdb, save_prices_to_duckdb

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def fetch_etf_prices(
    tickers: tuple[str, ...] = FULL_UNIVERSE,
    start_date: str = "2010-01-01",
) -> pd.DataFrame:
    """Download split- and dividend-adjusted daily ETF prices via yfinance."""
    raw = yf.download(
        tickers=list(tickers),
        start=start_date,
        end=(last_completed_session() + pd.Timedelta(days=1)).date().isoformat(),  # no unfinished day
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("yfinance returned empty DataFrame for ETF universe.")

    records: list[pd.DataFrame] = []
    if isinstance(raw.columns, pd.MultiIndex):
        close_df = raw["Close"]
        vol_df = raw["Volume"] if "Volume" in raw.columns.get_level_values(0) else None
        for ticker in tickers:
            if ticker not in close_df.columns:
                continue
            sub = pd.DataFrame(
                {
                    "trade_date": close_df.index,
                    "ticker": ticker,
                    "adj_close": pd.to_numeric(close_df[ticker], errors="coerce").values,
                    "volume": (
                        pd.to_numeric(vol_df[ticker], errors="coerce").values
                        if vol_df is not None and ticker in vol_df.columns
                        else 0.0
                    ),
                }
            ).dropna(subset=["adj_close"])
            records.append(sub)
    else:
        sub = pd.DataFrame(
            {
                "trade_date": raw.index,
                "ticker": tickers[0],
                "adj_close": pd.to_numeric(raw["Close"], errors="coerce").values,
                "volume": pd.to_numeric(raw.get("Volume", 0.0), errors="coerce").values,
            }
        ).dropna(subset=["adj_close"])
        records.append(sub)

    prices = pd.concat(records, ignore_index=True)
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
