"""Point-in-time S&P 500: who was in the index on each date, including companies that later left it.

The reference files were built from public SEC filings (see `reference/README.md`). They keep the history of every
member, because prices of delisted companies cannot be downloaded again. `index_update` adds what happened after they
were built, and the app's own tables take precedence.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from quant_engine.edgar_client import load_fundamentals
from quant_engine.index_update import COMPANIES_TABLE, CURRENT_TABLE, MEMBERS_TABLE, PRICES_TABLE, RENAMES_TABLE, read_live
from quant_engine.sp500_edgar import load_sp500_fundamentals
from quant_engine.sp500_universe import load_sp500_prices_wide
from quant_engine.storage import DEFAULT_DB_PATH, _connect, missing_tables, read_wide

REFERENCE_DIR = Path(__file__).parent / "reference"
# Holdings are filed every quarter, 60 days after it ends, so an updated list is at most about 155 days old.
MAX_SNAPSHOT_AGE_DAYS = 170


def _read_parquet(name: str) -> pd.DataFrame:
    con = duckdb.connect()
    try:
        return con.execute("SELECT * FROM read_parquet(?)", [str(REFERENCE_DIR / name)]).df()
    finally:
        con.close()


def load_reference_members() -> pd.DataFrame:
    df = _read_parquet("sp500_members.parquet")
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    return df


def load_reference_companies() -> pd.DataFrame:
    return pd.read_csv(REFERENCE_DIR / "sp500_companies.csv")


def load_security_ids() -> dict[str, str]:
    """CUSIP (or ISIN for foreign companies) -> ticker."""
    df = pd.read_csv(REFERENCE_DIR / "sp500_ids.csv", dtype=str)
    return dict(zip(df["security_id"], df["ticker"]))


def _renames(db_path: Path | None) -> dict[str, str]:
    df = read_live(RENAMES_TABLE, db_path)
    return {} if df is None else dict(zip(df["old_ticker"], df["new_ticker"]))


def load_reference_prices(db_path: Path | None = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Total-return prices in the reference files, dates x tickers."""
    path = str(REFERENCE_DIR / "sp500_prices.parquet").replace("'", "''")
    con = duckdb.connect()
    try:
        return read_wide(con, f"read_parquet('{path}')", "date").rename(columns=_renames(db_path))
    finally:
        con.close()


def load_members(db_path: Path | None = DEFAULT_DB_PATH, current: bool = True) -> pd.DataFrame:
    """Columns: snapshot_date, ticker, weight (share of the index fund). With no database, only the reference files.

    The last date is today's list, if it has been downloaded; `current=False` leaves only the quarterly lists.
    """
    df = load_reference_members()
    live = read_live(MEMBERS_TABLE, db_path)
    if live is not None:
        live["snapshot_date"] = pd.to_datetime(live["snapshot_date"])
        live = live[live["snapshot_date"] > df["snapshot_date"].max()]  # the reference files may have caught up since
        df = pd.concat([df, live[df.columns]], ignore_index=True)
    today = read_live(CURRENT_TABLE, db_path) if current else None
    if today is not None:
        today["snapshot_date"] = pd.to_datetime(today["snapshot_date"])
        df = pd.concat([df, today.loc[today["snapshot_date"] > df["snapshot_date"].max(), df.columns]], ignore_index=True)
    return df.assign(ticker=df["ticker"].replace(_renames(db_path)))


def snapshot_is_old(today: pd.Timestamp | None = None, db_path: Path | None = DEFAULT_DB_PATH) -> bool:
    """Whether the quarterly lists have stopped arriving."""
    age = (today or pd.Timestamp.today()) - load_members(db_path, current=False)["snapshot_date"].max()
    return age.days > MAX_SNAPSHOT_AGE_DAYS


def load_companies(db_path: Path | None = DEFAULT_DB_PATH) -> pd.DataFrame:
    df = load_reference_companies()
    live = read_live(COMPANIES_TABLE, db_path)
    if live is not None:
        df = pd.concat([df, live[~live["ticker"].isin(df["ticker"])]], ignore_index=True)
    return df.assign(ticker=df["ticker"].replace(_renames(db_path)))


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
    history = load_reference_prices(db_path)
    if not missing_tables((PRICES_TABLE,), db_path):
        con = _connect(db_path)
        try:
            history = read_wide(con, PRICES_TABLE).combine_first(history)
        finally:
            con.close()
    history = history.drop(columns=history.columns.intersection(current.columns))
    # The SEC files have no price on days without fails: carry the last one, but never past the delisting.
    history = history.reindex(current.index).astype(float)
    history = history.ffill().where(history.bfill().notna())
    return pd.concat([current, history], axis=1)


def add_missing_filings(current: pd.DataFrame, renames: dict[str, str]) -> pd.DataFrame:
    """`current` fundamentals plus the filings it lacks: removed members and legal predecessors
    (e.g. Disney before 2019, which files under another company id today)."""
    history = _read_parquet("sp500_fundamentals.parquet")
    history["ticker"] = history["ticker"].replace(renames)
    for df in (current, history):
        for col in ("filed_date", "period_end"):
            df[col] = pd.to_datetime(df[col])
    first_filed = current.groupby("ticker")["filed_date"].min()
    covered_from = history["ticker"].map(first_filed)
    extra = history[covered_from.isna() | (history["filed_date"] < covered_from)]
    return pd.concat([current, extra[current.columns]], ignore_index=True)


def load_history_fundamentals(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    return add_missing_filings(load_sp500_fundamentals(db_path), _renames(db_path))


# --- V4 stock sleeve -------------------------------------------------------------------------------------------------

V4_UNIVERSE_SIZE = 20


def load_largest_companies(db_path: Path | None = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Index weight by company since 2010: snapshot_date, ticker (its largest share class), weight (all classes)."""
    early = pd.read_csv(REFERENCE_DIR / "sp500_largest_2010_2016.csv", parse_dates=["snapshot_date"])
    members, companies = load_members(db_path), load_companies(db_path)
    cik = members["ticker"].map(companies.set_index("ticker")["cik"])
    company = cik.astype("string").fillna(members["ticker"])
    recent = (
        members.assign(company=company)
        .sort_values(["weight", "ticker"], ascending=[False, True])
        .groupby(["snapshot_date", "company"], as_index=False)
        .agg(ticker=("ticker", "first"), weight=("weight", "sum"))
    )
    early = early.assign(ticker=early["ticker"].replace(_renames(db_path)))
    out = pd.concat([early, recent[early.columns]], ignore_index=True)
    return out.sort_values(["snapshot_date", "weight", "ticker"], ascending=[True, False, True], ignore_index=True)


def v4_universe_as_of(largest: pd.DataFrame, as_of: pd.Timestamp) -> list[str]:
    """The V4 stock universe on a date: the largest companies in the latest holdings list known by then."""
    known = largest[largest["snapshot_date"] <= as_of]
    if known.empty:
        return []
    return known.loc[known["snapshot_date"] == known["snapshot_date"].max(), "ticker"].head(V4_UNIVERSE_SIZE).tolist()


def v4_universe_ever(largest: pd.DataFrame) -> list[str]:
    """Every ticker that was in the V4 universe at some point."""
    return sorted(set(largest.groupby("snapshot_date").head(V4_UNIVERSE_SIZE)["ticker"]))


def load_v4_fundamentals(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Fundamentals of the V4 stocks, including filings made under an older company id (e.g. Google before Alphabet)."""
    current = load_fundamentals(db_path)
    merged = add_missing_filings(current, _renames(db_path))
    return merged[merged["ticker"].isin(set(current["ticker"]))].reset_index(drop=True)
