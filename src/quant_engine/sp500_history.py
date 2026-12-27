"""Point-in-time S&P 500: who was in the index on each date, including companies that later left it.

The reference files were built from public SEC filings (see `reference/README.md`). They keep the history of every
member, because prices of delisted companies cannot be downloaded again. The app's own tables take precedence.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from quant_engine.sp500_edgar import load_sp500_fundamentals
from quant_engine.sp500_universe import load_sp500_prices_wide
from quant_engine.storage import DEFAULT_DB_PATH

REFERENCE_DIR = Path(__file__).parent / "reference"
# Past this age the latest membership snapshot no longer describes the current index well.
MAX_SNAPSHOT_AGE_DAYS = 120


def _read_parquet(name: str) -> pd.DataFrame:
    con = duckdb.connect()
    try:
        return con.execute("SELECT * FROM read_parquet(?)", [str(REFERENCE_DIR / name)]).df()
    finally:
        con.close()


def load_members() -> pd.DataFrame:
    """Columns: snapshot_date, ticker, weight (share of the index fund)."""
    df = _read_parquet("sp500_members.parquet")
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    return df


def snapshot_is_old(today: pd.Timestamp | None = None) -> bool:
    age = (today or pd.Timestamp.today()) - load_members()["snapshot_date"].max()
    return age.days > MAX_SNAPSHOT_AGE_DAYS


def load_companies() -> pd.DataFrame:
    return pd.read_csv(REFERENCE_DIR / "sp500_companies.csv")


def members_as_of(members: pd.DataFrame, companies: pd.DataFrame, as_of: pd.Timestamp) -> list[str]:
    """Members in the latest snapshot on or before `as_of`, one share class (the largest) per company."""
    known = members[members["snapshot_date"] <= as_of]
    if known.empty:
        return []
    snap = known[known["snapshot_date"] == known["snapshot_date"].max()]
    cik = snap["ticker"].map(companies.set_index("ticker")["cik"])
    company = cik.astype("string").fillna(snap["ticker"])
    ranked = snap.assign(company=company).sort_values(["weight", "ticker"], ascending=[False, True])
    return sorted(ranked.drop_duplicates("company")["ticker"])


def load_history_prices(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Total-return prices, dates x tickers: the app's own table, plus members it does not cover."""
    current = load_sp500_prices_wide(db_path)
    history = _read_parquet("sp500_prices.parquet")
    history["date"] = pd.to_datetime(history["date"])
    history = history[~history["ticker"].isin(current.columns)]
    wide = history.pivot(index="date", columns="ticker", values="adj_close").reindex(current.index)
    return pd.concat([current, wide.astype(float)], axis=1)


def load_history_fundamentals(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """The app's fundamentals, plus filings it does not cover: removed members and legal predecessors
    (e.g. Disney before 2019, which files under another company id today)."""
    current = load_sp500_fundamentals(db_path)
    history = _read_parquet("sp500_fundamentals.parquet")
    for df in (current, history):
        for col in ("filed_date", "period_end"):
            df[col] = pd.to_datetime(df[col])
    first_filed = current.groupby("ticker")["filed_date"].min()
    covered_from = history["ticker"].map(first_filed)
    extra = history[covered_from.isna() | (history["filed_date"] < covered_from)]
    return pd.concat([current, extra[current.columns]], ignore_index=True)
