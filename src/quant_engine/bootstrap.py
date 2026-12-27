"""Download the data each dashboard action needs when it is missing (e.g. a fresh Streamlit Cloud container)."""

from __future__ import annotations

from pathlib import Path

from quant_engine import edgar_client, sp500_edgar, sp500_universe
from quant_engine.data import ingest_all_market_data
from quant_engine.index_update import ensure_index_members, update_departed_members
from quant_engine.sp500_history import load_largest_companies, v4_universe_ever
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


def _missing_tickers(table: str, tickers: list[str], db_path: Path) -> list[str]:
    if missing_tables((table,), db_path):
        return tickers
    con = _connect(db_path)
    try:
        stored = {row[0] for row in con.execute(f"SELECT DISTINCT ticker FROM {table}").fetchall()}
    finally:
        con.close()
    return [t for t in tickers if t not in stored]


def ensure_v4_inputs(db_path: Path = DEFAULT_DB_PATH, refresh: bool = False) -> None:
    """Market data plus the V4 stock sleeve: every company that was among the 20 largest at some point."""
    ensure_market_data(db_path, refresh=refresh)
    ensure_index_members(db_path, force=refresh)
    # The hand-picked list is only kept to measure survivorship bias in the stress tests.
    tickers = sorted({*v4_universe_ever(load_largest_companies(db_path)), *edgar_client.HINDSIGHT_UNIVERSE})
    if refresh or _missing_tickers(edgar_client.FUNDAMENTALS_TABLE, tickers, db_path):
        edgar_client.fetch_and_save_sec_fundamentals(tickers, db_path=db_path)
    if refresh or _missing_tickers("equity_prices_daily", tickers, db_path):
        edgar_client.fetch_and_save_equity_prices(tickers, db_path=db_path)
    for table in (edgar_client.FUNDAMENTALS_TABLE, "equity_prices_daily"):
        still_missing = _missing_tickers(table, tickers, db_path)
        if still_missing:
            raise RuntimeError(f"Download finished without data for {', '.join(still_missing)}; try again later.")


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


def _ensure_sp500_inputs(db_path: Path, departed: bool) -> None:
    ensure_market_data(db_path, refresh=True)
    sp500_universe.download_and_save_sp500_universe(db_path=db_path)
    ciks: dict[str, int | None] = {}
    if departed:
        ensure_index_members(db_path, force=True)
        prices = sp500_universe.load_sp500_prices_wide(db_path)
        ciks = update_departed_members(prices.index, set(prices.columns), db_path)
    sp500_edgar.ingest_sp500_edgar(db_path=db_path, departed=ciks)
    if _sp500_coverage(db_path) < MIN_SP500_COVERAGE:
        raise RuntimeError("SEC EDGAR returned fundamentals for too few S&P 500 companies; try again later.")


def ensure_v6_inputs(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Bring the S&P 500 inputs up to date. The first run downloads ~500 companies and takes minutes.

    Prices are always refreshed. SEC data is only requested for companies that are missing (including after
    an interrupted run) or due for a new filing.
    """
    _ensure_sp500_inputs(db_path, departed=False)


def ensure_v7_inputs(db_path: Path = DEFAULT_DB_PATH) -> None:
    """The V6 inputs, plus the current list of index members and the companies that left it recently.

    The older history of past members ships with the app (`quant_engine/reference`).
    """
    _ensure_sp500_inputs(db_path, departed=True)


if __name__ == "__main__":
    ensure_v4_inputs(refresh=True)
