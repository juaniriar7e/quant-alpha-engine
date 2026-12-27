"""V5 Scale-Up Universe Loader: S&P 500 + ~15 Global ADRs / Opportunity Leaders.

Fetches S&P 500 constituents from DataHub CSV, appends high-liquidity global ADRs,
batch-downloads 2016-present split/dividend-adjusted daily close prices via yfinance,
and persists into DuckDB tables `sp500_constituents` and `sp500_prices_daily`.
"""

from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import yfinance as yf

from quant_engine.storage import DEFAULT_DB_PATH, _connect

SP500_CSV_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"

GLOBAL_OPPORTUNITIES: list[tuple[str, str]] = [
    ("TSM", "Information Technology"),
    ("ASML", "Information Technology"),
    ("NVO", "Health Care"),
    ("SAP", "Information Technology"),
    ("MELI", "Consumer Discretionary"),
    ("NU", "Financials"),
    ("SHOP", "Information Technology"),
    ("SPOT", "Communication Services"),
    ("ARM", "Information Technology"),
    ("PLTR", "Information Technology"),
    ("COIN", "Financials"),
    ("SONY", "Consumer Discretionary"),
    ("TM", "Consumer Discretionary"),
    ("BABA", "Consumer Discretionary"),
    ("SE", "Communication Services"),
]


def fetch_sp500_plus_global_constituents() -> pd.DataFrame:
    """Fetch S&P 500 symbols + GICS Sector and append global ADRs/leaders."""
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
    extra = pd.DataFrame(GLOBAL_OPPORTUNITIES, columns=["ticker", "sector"])
    combined = pd.concat([out, extra], ignore_index=True).drop_duplicates(subset=["ticker"], keep="first")
    return combined.sort_values("ticker").reset_index(drop=True)


def download_and_save_sp500_universe(
    start: str = "2016-01-01",
    end: str | None = None,
    chunk_size: int = 100,
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[int, int]:
    """Download adjusted closes in chunks of 100 and persist into DuckDB."""
    end_str = end or date.today().isoformat()
    const_df = fetch_sp500_plus_global_constituents()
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

    if not price_frames:
        raise RuntimeError("No S&P 500 price data downloaded.")

    long_df = pd.concat(price_frames, ignore_index=True)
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
        df = con.execute("SELECT trade_date, ticker, adj_close FROM sp500_prices_daily ORDER BY trade_date, ticker").df()
    finally:
        con.close()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.pivot(index="trade_date", columns="ticker", values="adj_close").sort_index().ffill()


def main() -> None:
    download_and_save_sp500_universe()


if __name__ == "__main__":
    main()
