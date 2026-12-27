"""Full S&P 500 + Global ADRs Point-in-Time SEC EDGAR Fundamental Ingester.

Extracts strictly point-in-time `10-K` and `10-Q` USD facts indexed by `filed_date`
(NEVER `period_end`!) into DuckDB table `sec_edgar_fundamentals_sp500_ttm`.
Income, revenue and cash-flow facts are trailing twelve months (see `edgar_client`).
Resumable: skips tickers whose latest filing is recent, and re-fetches the ones due for a new filing.
"""

from __future__ import annotations

import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from quant_engine.edgar_client import (
    EQUITY_TAGS,
    NET_INCOME_TAGS,
    REVENUE_TAGS,
    SEC_FACTS_URL_TMPL,
    _extract_ttm_series,
    _extract_us_gaap_series,
    _http_get_json,
    fetch_ticker_to_cik,
)
from quant_engine.sp500_universe import load_sp500_constituents
from quant_engine.storage import DEFAULT_DB_PATH, _connect

SP500_FUNDAMENTALS_TABLE = "sec_edgar_fundamentals_sp500_ttm"
# Companies file every quarter, so an older latest filing means a newer one should be available.
REFETCH_AFTER_DAYS = 95
OCF_TAGS: tuple[str, ...] = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)


def _parse_sp500_facts(ticker: str, facts: dict[str, Any]) -> pd.DataFrame:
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
    ocf = _extract_ttm_series(facts, OCF_TAGS).rename(columns={"val": "ocf"})

    if assets.empty:
        return pd.DataFrame()

    m = assets.merge(equity, on=["period_end", "filed_date", "form"], how="outer")
    m = m.merge(net_inc, on=["period_end", "filed_date", "form"], how="outer")
    m = m.merge(op_inc, on=["period_end", "filed_date", "form"], how="outer")
    m = m.merge(rev, on=["period_end", "filed_date", "form"], how="outer")
    m = m.merge(ocf, on=["period_end", "filed_date", "form"], how="outer")

    m["operating_margin"] = (m["operating_income"] / m["revenues"].where(m["revenues"] > 0)).clip(-0.5, 0.8)
    # TTM ratios of asset-light companies can exceed 50% (e.g. VRSN, NVDA)
    m["roa"] = (m["net_income"] / m["assets"].where(m["assets"] > 0)).clip(-1.0, 1.0)
    m["equity_ratio"] = (m["equity"] / m["assets"].where(m["assets"] > 0)).clip(-0.2, 1.0)
    m["ocf_to_assets"] = (m["ocf"] / m["assets"].where(m["assets"] > 0)).clip(-1.0, 1.0)

    m["ticker"] = ticker
    out = m[
        [
            "ticker",
            "filed_date",
            "period_end",
            "form",
            "operating_margin",
            "roa",
            "equity_ratio",
            "ocf_to_assets",
        ]
    ].dropna(subset=["filed_date"])
    out = out.dropna(how="all", subset=["operating_margin", "roa", "equity_ratio", "ocf_to_assets"])
    return out.sort_values(["ticker", "filed_date", "period_end"]).reset_index(drop=True)


def _fetch_facts(cik: int, attempts: int = 3) -> dict[str, Any]:
    """Download companyfacts, retrying transient failures (404 means the company has none)."""
    for attempt in range(1, attempts + 1):
        try:
            return _http_get_json(SEC_FACTS_URL_TMPL.format(cik=cik))
        except urllib.error.HTTPError as exc:
            if exc.code == 404 or attempt == attempts:
                raise
        except OSError:
            if attempt == attempts:
                raise
        time.sleep(2.0 * attempt)
    raise AssertionError("unreachable")


def _ensure_table(con: Any) -> None:
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {SP500_FUNDAMENTALS_TABLE} (
            ticker VARCHAR,
            filed_date DATE,
            period_end DATE,
            form VARCHAR,
            operating_margin DOUBLE,
            roa DOUBLE,
            equity_ratio DOUBLE,
            ocf_to_assets DOUBLE
        )
        """
    )


def ingest_sp500_edgar(db_path: Path = DEFAULT_DB_PATH, departed: dict[str, int | None] | None = None) -> tuple[int, int]:
    """Fundamentals of the current constituents, plus `departed` members (ticker -> SEC company id)."""
    departed = departed or {}
    tickers = [*load_sp500_constituents(db_path)["ticker"], *departed]

    con = _connect(db_path)
    try:
        _ensure_table(con)
        existing = {
            row[0]
            for row in con.execute(
                f"""
                SELECT ticker FROM {SP500_FUNDAMENTALS_TABLE}
                GROUP BY ticker HAVING MAX(filed_date) >= current_date - {REFETCH_AFTER_DAYS}
                """
            ).fetchall()
        }
    finally:
        con.close()

    todo = [t for t in tickers if t not in existing]
    print(f"[SP500-EDGAR] Total tickers={len(tickers)}, cached={len(existing)}, to_fetch={len(todo)}")

    cik_map = fetch_ticker_to_cik()
    failed: list[str] = []

    def fetch(ticker: str) -> pd.DataFrame | None:
        cik = departed.get(ticker) or cik_map.get(ticker) or cik_map.get(ticker.replace("-", "."))
        if cik is None:
            return None
        try:
            return _parse_sp500_facts(ticker, _fetch_facts(cik))
        except Exception as exc:
            failed.append(ticker)
            print(f"[SP500-EDGAR] Warning: {ticker} failed ({exc}); the next refresh will retry it.")
            return None
        finally:
            time.sleep(0.3)  # with 4 downloads at a time, stays under the SEC limit of 10 requests per second

    fetched = 0
    for start in range(0, len(todo), 50):
        with ThreadPoolExecutor(4) as pool:
            batch = [df for df in pool.map(fetch, todo[start : start + 50]) if df is not None and not df.empty]
        fetched += len(batch)
        if batch:
            chunk_df = pd.concat(batch, ignore_index=True)
            con = _connect(db_path)
            try:
                con.register("_tmp_s5_fund", chunk_df)
                con.execute(
                    f"DELETE FROM {SP500_FUNDAMENTALS_TABLE} WHERE ticker IN (SELECT ticker FROM _tmp_s5_fund)"
                )
                con.execute(
                    f"""
                    INSERT INTO {SP500_FUNDAMENTALS_TABLE}
                    SELECT
                        CAST(ticker AS VARCHAR),
                        CAST(filed_date AS DATE),
                        CAST(period_end AS DATE),
                        CAST(form AS VARCHAR),
                        CAST(operating_margin AS DOUBLE),
                        CAST(roa AS DOUBLE),
                        CAST(equity_ratio AS DOUBLE),
                        CAST(ocf_to_assets AS DOUBLE)
                    FROM _tmp_s5_fund
                    """
                )
                con.unregister("_tmp_s5_fund")
            finally:
                con.close()
        print(f"[{min(start + 50, len(todo))}/{len(todo)}] fetched={fetched} (saved batch to DuckDB)")

    con = _connect(db_path)
    try:
        n_companies = int(
            con.execute(f"SELECT COUNT(DISTINCT ticker) FROM {SP500_FUNDAMENTALS_TABLE}").fetchone()[0]
        )
        n_rows = int(con.execute(f"SELECT COUNT(*) FROM {SP500_FUNDAMENTALS_TABLE}").fetchone()[0])
    finally:
        con.close()
    print(f"[SP500-EDGAR] DONE: {n_companies} companies, {n_rows:,} filing rows in DuckDB, {len(failed)} failed.")
    return n_companies, n_rows


def load_sp500_fundamentals(db_path: Path = DEFAULT_DB_PATH, include_departed: bool = False) -> pd.DataFrame:
    """Fundamentals of the current constituents, and of companies that left the index if `include_departed`."""
    where = "" if include_departed else "WHERE ticker IN (SELECT ticker FROM sp500_constituents)"
    con = _connect(db_path)
    try:
        df = con.execute(
            f"""
            SELECT ticker, filed_date, period_end, form, operating_margin, roa, equity_ratio, ocf_to_assets
            FROM {SP500_FUNDAMENTALS_TABLE} {where}
            ORDER BY ticker, filed_date, period_end
            """
        ).df()
    finally:
        con.close()
    df["filed_date"] = pd.to_datetime(df["filed_date"])
    df["period_end"] = pd.to_datetime(df["period_end"])
    return df


def main() -> None:
    ingest_sp500_edgar()


if __name__ == "__main__":
    main()
