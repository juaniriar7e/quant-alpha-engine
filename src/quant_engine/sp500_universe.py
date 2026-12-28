"""Today's S&P 500 members and their prices.

Fetches the constituents from the DataHub CSV, batch-downloads 2016-present split/dividend-adjusted daily close prices via yfinance,
and persists into DuckDB tables `sp500_constituents` and `sp500_prices_daily`.
"""

from __future__ import annotations

import io
from pathlib import Path

import httpx
import pandas as pd
import yfinance as yf

from quant_engine.market_calendar import last_completed_session
from quant_engine.storage import DEFAULT_DB_PATH, _connect, read_wide, release_memory

SP500_CSV_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"

MIN_PRICED = 0.95  # below this share of members with prices, the download failed


def fetch_sp500_constituents() -> pd.DataFrame:
    """Today's S&P 500 members: ticker, sector (GICS), name."""
    resp = httpx.get(SP500_CSV_URL, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    sym_col = "Symbol" if "Symbol" in df.columns else df.columns[0]
    sec_col = "GICS Sector" if "GICS Sector" in df.columns else "Sector"

    out = pd.DataFrame(
        {
            "ticker": df[sym_col].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False),
            "sector": df[sec_col].astype(str).str.strip(),
            "name": df["Security"].astype(str).str.strip() if "Security" in df.columns else "",
        }
    )
    return out.drop_duplicates(subset=["ticker"]).sort_values("ticker").reset_index(drop=True)


def download_and_save_sp500_universe(
    start: str = "2016-01-01",
    end: str | None = None,
    chunk_size: int = 100,
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[int, int]:
    """Download adjusted closes in chunks of 100 and persist into DuckDB."""
    end_str = end or (last_completed_session() + pd.Timedelta(days=1)).date().isoformat()  # no unfinished day
    const_df = fetch_sp500_constituents()
    tickers = const_df["ticker"].tolist()
    print(f"[SP500] Fetched {len(tickers)} unique tickers ({start} -> {end_str}).")

    price_frames: list[pd.DataFrame] = []
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        print(f"[SP500] Downloading chunk {i // chunk_size + 1}/{(len(tickers) + chunk_size - 1) // chunk_size} ({len(chunk)} tickers)...")
        raw = yf.download(
            chunk,
            start=start,
            end=end_str,
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        if raw.empty:
            continue
        close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        if isinstance(close, pd.Series):
            close = close.to_frame(name=chunk[0])
        for t in close.columns:
            s = close[t].dropna()
            if len(s) < 60:
                continue
            price_frames.append(
                pd.DataFrame(
                    {
                        "trade_date": s.index,
                        "ticker": str(t),
                        "adj_close": s.to_numpy(dtype=float),
                    }
                )
            )

    if len(price_frames) < MIN_PRICED * len(tickers):
        raise RuntimeError(
            f"Yahoo returned prices for only {len(price_frames)} of {len(tickers)} companies, so the stored ones were kept; "
            "try again later."
        )

    long_df = pd.concat(price_frames, ignore_index=True)
    del price_frames
    con = _connect(db_path)
    try:
        con.register("_tmp_const", const_df)
        con.execute(
            """
            CREATE OR REPLACE TABLE sp500_constituents AS
            SELECT CAST(ticker AS VARCHAR) AS ticker, CAST(sector AS VARCHAR) AS sector
            FROM _tmp_const
            ORDER BY ticker
            """
        )
        con.unregister("_tmp_const")

        con.register("_tmp_sp500_px", long_df)
        con.execute(
            """
            CREATE OR REPLACE TABLE sp500_prices_daily AS
            SELECT
                CAST(trade_date AS DATE) AS trade_date,
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(adj_close AS DOUBLE) AS adj_close
            FROM _tmp_sp500_px
            WHERE adj_close IS NOT NULL AND adj_close > 0
            ORDER BY trade_date, ticker
            """
        )
        con.unregister("_tmp_sp500_px")

        n_const = int(con.execute("SELECT COUNT(*) FROM sp500_constituents").fetchone()[0])
        n_px = int(con.execute("SELECT COUNT(*) FROM sp500_prices_daily").fetchone()[0])
    finally:
        con.close()

    del long_df
    release_memory()
    print(f"[SP500] Saved {n_const} constituents and {n_px:,} daily price rows to DuckDB.")
    return n_const, n_px


def load_sp500_constituents(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    con = _connect(db_path)
    try:
        return con.execute("SELECT ticker, sector FROM sp500_constituents ORDER BY ticker").df()
    finally:
        con.close()


def load_sp500_prices_wide(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    con = _connect(db_path)
    try:
        return read_wide(con, "sp500_prices_daily").ffill()
    finally:
        con.close()


def main() -> None:
    download_and_save_sp500_universe()


if __name__ == "__main__":
    main()
