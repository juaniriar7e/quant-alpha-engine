"""Download the data each dashboard action needs when it is missing (e.g. a fresh Streamlit Cloud container)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant_engine import edgar_client, sp500_edgar, sp500_universe
from quant_engine.data import ingest_all_market_data
from quant_engine.index_update import ensure_index_members, update_departed_members
from quant_engine.market_calendar import last_completed_session
from quant_engine.sp500_history import load_largest_companies, v4_universe_ever
from quant_engine.storage import DEFAULT_DB_PATH, _connect, missing_tables, release_memory

MARKET_TABLES = ("market_prices_daily", "macro_fred_daily")

# Some members never yield fundamentals (foreign filers use 20-F), so full coverage is not expected.
MIN_SP500_COVERAGE = 0.90


def _require(tables: tuple[str, ...], db_path: Path) -> None:
    still_missing = missing_tables(tables, db_path)
    if still_missing:
        raise RuntimeError(f"Download finished but these tables are still empty: {', '.join(still_missing)}.")


def ensure_market_data(db_path: Path = DEFAULT_DB_PATH, refresh: bool = False) -> None:
    """ETF prices and FRED macro series."""
    release_memory()
    if refresh or missing_tables(MARKET_TABLES, db_path):
        ingest_all_market_data(db_path=db_path)
    _require(MARKET_TABLES, db_path)
    if "VIXCLS" not in _stored("macro_fred_daily", "series_id", db_path):
        raise RuntimeError("FRED did not return the VIX, which the risk brakes need; try again later.")


def _query(sql: str, db_path: Path) -> list[tuple]:
    con = _connect(db_path)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _stored(table: str, column: str, db_path: Path) -> set[str]:
    return {row[0] for row in _query(f"SELECT DISTINCT {column} FROM {table}", db_path)}


def _missing_tickers(table: str, tickers: list[str], db_path: Path) -> list[str]:
    stored = set() if missing_tables((table,), db_path) else _stored(table, "ticker", db_path)
    return [t for t in tickers if t not in stored]


def _last_price_date(table: str, db_path: Path) -> pd.Timestamp:
    if missing_tables((table,), db_path):
        return pd.Timestamp.min
    return pd.Timestamp(_query(f"SELECT MAX(trade_date) FROM {table}", db_path)[0][0])


def ensure_v4_inputs(db_path: Path = DEFAULT_DB_PATH, refresh: bool = False) -> None:
    """Market data plus the V4 stock sleeve: every company that was among the 20 largest at some point."""
    ensure_market_data(db_path, refresh=refresh)
    ensure_index_members(db_path, force=refresh)
    # The hand-picked list is only kept to measure survivorship bias in the stress tests.
    tickers = sorted({*v4_universe_ever(load_largest_companies(db_path)), *edgar_client.HINDSIGHT_UNIVERSE})
    # Other buttons refresh the ETF prices alone; both sleeves must end on the same day.
    refresh = refresh or _last_price_date("equity_prices_daily", db_path) != _last_price_date("market_prices_daily", db_path)
    if refresh or _missing_tickers(edgar_client.FUNDAMENTALS_TABLE, tickers, db_path):
        edgar_client.fetch_and_save_sec_fundamentals(tickers, db_path=db_path)
    if refresh or _missing_tickers("equity_prices_daily", tickers, db_path):
        edgar_client.fetch_and_save_equity_prices(tickers, db_path=db_path)
    for table in (edgar_client.FUNDAMENTALS_TABLE, "equity_prices_daily"):
        still_missing = _missing_tickers(table, tickers, db_path)
        if still_missing:
            raise RuntimeError(f"Download finished without data for {', '.join(still_missing)}; try again later.")


def ensure_order_inputs(mode: str, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Data for paper orders, downloaded again unless it already includes the last session."""
    refresh = _last_price_date("market_prices_daily", db_path) < last_completed_session()
    if mode == "etf":
        ensure_market_data(db_path, refresh=refresh)
    else:
        ensure_v4_inputs(db_path, refresh=refresh)


def _sp500_coverage(db_path: Path) -> float:
    """Share of S&P 500 members that already have fundamentals."""
    if missing_tables((sp500_edgar.SP500_FUNDAMENTALS_TABLE, "sp500_constituents"), db_path):
        return 0.0
    con = _connect(db_path)
    try:
        return float(
            con.execute(
                f"""
                SELECT AVG((ticker IN (SELECT ticker FROM {sp500_edgar.SP500_FUNDAMENTALS_TABLE}))::INT)
                FROM sp500_constituents
                """
            ).fetchone()[0]
        )
    finally:
        con.close()


def ensure_sp500_inputs(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Bring the V5, V6 and V7 inputs up to date. The first run downloads ~500 companies and takes minutes.

    Prices and the list of index members are always refreshed. SEC data is only requested for companies that are missing
    (including after an interrupted run) or due for a new filing. The history of companies that left the index ships
    with the app (`quant_engine/reference`).
    """
    ensure_market_data(db_path, refresh=True)
    sp500_universe.download_and_save_sp500_universe(db_path=db_path)
    ensure_index_members(db_path, force=True)
    prices = sp500_universe.load_sp500_prices_wide(db_path)
    departed = update_departed_members(prices.index, set(prices.columns), db_path)
    sp500_edgar.ingest_sp500_edgar(db_path=db_path, departed=departed)
    if _sp500_coverage(db_path) < MIN_SP500_COVERAGE:
        raise RuntimeError("SEC EDGAR returned fundamentals for too few S&P 500 companies; try again later.")


if __name__ == "__main__":
    ensure_v4_inputs(refresh=True)
