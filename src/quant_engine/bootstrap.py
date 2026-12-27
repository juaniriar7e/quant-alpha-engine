"""Download the data each dashboard action needs when it is missing (e.g. a fresh Streamlit Cloud container)."""

from __future__ import annotations

from pathlib import Path

from quant_engine import edgar_client, sp500_edgar, sp500_universe
from quant_engine.data import ingest_all_market_data
from quant_engine.storage import DEFAULT_DB_PATH, _connect, missing_tables

MARKET_TABLES = ("market_prices_daily", "macro_fred_daily")

# Some members never yield fundamentals (foreign filers use 20-F), so full coverage is not expected.
MIN_SP500_COVERAGE = 0.90


def _require(tables: tuple[str, ...], db_path: Path) -> None:
    still_missing = missing_tables(tables, db_path)
    if still_missing:
        raise RuntimeError(f"Download finished but these tables are still empty: {', '.join(still_missing)}.")


def ensure_market_data(db_path: Path = DEFAULT_DB_PATH, refresh: bool = False) -> None:
    """ETF prices and FRED macro series."""
    if refresh or missing_tables(MARKET_TABLES, db_path):
        ingest_all_market_data(db_path=db_path)
    _require(MARKET_TABLES, db_path)


def ensure_v4_inputs(db_path: Path = DEFAULT_DB_PATH, refresh: bool = False) -> None:
    """Market data plus the V4 stock sleeve (20 equities: SEC fundamentals and prices)."""
    ensure_market_data(db_path, refresh=refresh)
    if refresh or missing_tables((edgar_client.FUNDAMENTALS_TABLE,), db_path):
        edgar_client.fetch_and_save_sec_fundamentals(db_path=db_path)
    if refresh or missing_tables(("equity_prices_daily",), db_path):
        edgar_client.fetch_and_save_equity_prices(db_path=db_path)


def _sp500_coverage(db_path: Path) -> float:
    """Share of S&P 500 members that already have fundamentals."""
    if missing_tables((sp500_edgar.SP500_FUNDAMENTALS_TABLE, "sp500_constituents"), db_path):
        return 0.0
    con = _connect(db_path)
    try:
        return float(
            con.execute(
                f"""
                SELECT (SELECT COUNT(DISTINCT ticker) FROM {sp500_edgar.SP500_FUNDAMENTALS_TABLE})
                       / (SELECT COUNT(*) FROM sp500_constituents)
                """
            ).fetchone()[0]
        )
    finally:
        con.close()


def ensure_v6_inputs(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Bring the S&P 500 inputs up to date. The first run downloads ~500 companies and takes minutes.

    Prices are always refreshed. SEC data is only requested for companies that are missing (including after
    an interrupted run) or due for a new filing.
    """
    ensure_market_data(db_path, refresh=True)
    sp500_universe.download_and_save_sp500_universe(db_path=db_path)
    sp500_edgar.ingest_sp500_edgar(db_path=db_path)
    if _sp500_coverage(db_path) < MIN_SP500_COVERAGE:
        raise RuntimeError("SEC EDGAR returned fundamentals for too few S&P 500 companies; try again later.")


def ensure_v7_inputs(db_path: Path = DEFAULT_DB_PATH) -> None:
    """V7 needs the V6 tables; the history of past members ships with the app (`quant_engine/reference`)."""
    ensure_v6_inputs(db_path)
