"""DuckDB storage layer for point-in-time prices, FRED macro data, and paper trading ledger."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from quant_engine.schemas import MonthlyOrderSheet

DEFAULT_DB_PATH = Path("data/quant_market.duckdb")


def _connect(db_path: Path = DEFAULT_DB_PATH) -> duckdb.DuckDBPyConnection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def missing_tables(tables: tuple[str, ...], db_path: Path = DEFAULT_DB_PATH) -> list[str]:
    """Return which of `tables` are absent or empty (a DuckDB file can exist without the data a step needs)."""
    if not db_path.exists():
        return list(tables)
    con = _connect(db_path)
    try:
        present = {row[0] for row in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        return [
            t for t in tables if t not in present or con.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone() is None
        ]
    finally:
        con.close()


def save_prices_to_duckdb(prices_long: pd.DataFrame, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Persist daily adjusted ETF prices in long format (trade_date, ticker, adj_close, volume)."""
    con = _connect(db_path)
    try:
        con.register("_tmp_prices", prices_long)
        con.execute(
            """
            CREATE OR REPLACE TABLE market_prices_daily AS
            SELECT
                CAST(trade_date AS DATE) AS trade_date,
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(adj_close AS DOUBLE) AS adj_close,
                CAST(volume AS DOUBLE) AS volume
            FROM _tmp_prices
            WHERE adj_close IS NOT NULL AND adj_close > 0
            ORDER BY trade_date, ticker
            """
        )
        con.unregister("_tmp_prices")
        return int(con.execute("SELECT COUNT(*) FROM market_prices_daily").fetchone()[0])
    finally:
        con.close()


def save_macro_to_duckdb(macro_long: pd.DataFrame, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Persist daily FRED macro series (obs_date, series_id, value)."""
    con = _connect(db_path)
    try:
        con.register("_tmp_macro", macro_long)
        con.execute(
            """
            CREATE OR REPLACE TABLE macro_fred_daily AS
            SELECT
                CAST(obs_date AS DATE) AS obs_date,
                CAST(series_id AS VARCHAR) AS series_id,
                CAST(value AS DOUBLE) AS value
            FROM _tmp_macro
            WHERE value IS NOT NULL
            ORDER BY obs_date, series_id
            """
        )
        con.unregister("_tmp_macro")
        return int(con.execute("SELECT COUNT(*) FROM macro_fred_daily").fetchone()[0])
    finally:
        con.close()


def load_prices_wide(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load adjusted close prices as a clean wide DataFrame (index=DatetimeIndex, cols=tickers)."""
    con = _connect(db_path)
    try:
        df = con.execute(
            "SELECT trade_date, ticker, adj_close FROM market_prices_daily ORDER BY trade_date, ticker"
        ).df()
    finally:
        con.close()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    wide = df.pivot(index="trade_date", columns="ticker", values="adj_close").sort_index()
    return wide.ffill()


def load_macro_wide(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load FRED macro series as a clean wide DataFrame (index=DatetimeIndex, cols=series_id)."""
    con = _connect(db_path)
    try:
        df = con.execute(
            "SELECT obs_date, series_id, value FROM macro_fred_daily ORDER BY obs_date, series_id"
        ).df()
    finally:
        con.close()
    if df.empty:
        return pd.DataFrame()
    df["obs_date"] = pd.to_datetime(df["obs_date"])
    wide = df.pivot(index="obs_date", columns="series_id", values="value").sort_index()
    return wide.ffill()


def record_paper_order_sheet(sheet: MonthlyOrderSheet, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Append an auditable paper-trading order sheet snapshot to DuckDB."""
    con = _connect(db_path)
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_order_ledger (
                logged_at TIMESTAMPTZ,
                as_of_date DATE,
                regime_label VARCHAR,
                portfolio_value_usd DOUBLE,
                ticker VARCHAR,
                action VARCHAR,
                target_weight DOUBLE,
                delta_weight DOUBLE,
                target_notional_usd DOUBLE,
                est_shares DOUBLE,
                last_close DOUBLE,
                reason VARCHAR
            )
            """
        )
        now = datetime.now(timezone.utc)
        rows = [
            (
                now,
                sheet.as_of_date,
                sheet.regime_label,
                sheet.portfolio_value_usd,
                o.ticker,
                o.action,
                o.target_weight,
                o.delta_weight,
                o.target_notional_usd,
                o.est_shares,
                o.last_close,
                o.reason,
            )
            for o in sheet.orders
        ]
        con.executemany(
            "INSERT INTO paper_order_ledger VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        return len(rows)
    finally:
        con.close()
