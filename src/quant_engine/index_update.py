"""Keep the S&P 500 history current without rebuilding the reference files.

The largest S&P 500 ETF (SPY) files its holdings with the SEC every quarter, about 60 days after the quarter ends.
`update_index_members` reads the filings that are newer than the reference files and stores them in DuckDB.
`update_departed_members` then keeps the prices of companies that left the index after the reference files were built,
so survivorship bias does not creep back in. Everything here can be downloaded again if the database is lost.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from quant_engine.edgar_client import SEC_HEADERS, SEC_TICKERS_URL
from quant_engine.sp500_universe import fetch_sp500_plus_global_constituents
from quant_engine.storage import DEFAULT_DB_PATH, _connect, missing_tables

SPY_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK0000884394.json"
SPY_FILING_URL = "https://www.sec.gov/Archives/edgar/data/884394/{accession}/primary_doc.xml"
FAILS_PAGE_URL = "https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data"

MEMBERS_TABLE = "sp500_live_members"  # snapshot_date, ticker, weight
COMPANIES_TABLE = "sp500_live_companies"  # ticker, name, sector, cik
RENAMES_TABLE = "sp500_live_renames"  # old_ticker, new_ticker
PRICES_TABLE = "sp500_departed_prices"  # trade_date, ticker, adj_close
CHECK_TABLE = "sp500_live_next_check"  # next_check (UTC)

_NPORT = {"n": "http://www.sec.gov/edgar/nport"}
_NAME_NOISE = re.compile(r"\b(the|inc|corp|corporation|co|company|cos|plc|ltd|limited|nv|sa|holdings?|group|class [abc]|de)\b")
# A holding list that is this incomplete is a parsing problem, not an index change.
_MIN_HOLDINGS, _MIN_MAPPED = 480, 0.99
_MAX_FAILS_GAP_DAYS = 25


@dataclass(frozen=True)
class IndexUpdate:
    latest_snapshot: pd.Timestamp
    new_snapshots: int
    renames: dict[str, str]
    unmapped: tuple[str, ...]


def _get(url: str, attempts: int = 3) -> bytes:
    for attempt in range(1, attempts + 1):
        time.sleep(0.15)  # the SEC allows 10 requests per second
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=SEC_HEADERS), timeout=30) as resp:
                return resp.read()
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(2.0 * attempt)
    raise AssertionError("unreachable")


def _plain(symbol: str) -> str:
    """BRK-B, BRK.B and BRKB are the same symbol."""
    return re.sub(r"[^A-Z0-9]", "", symbol.upper())


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", _NAME_NOISE.sub("", re.sub(r"[.,/&]", " ", name.lower())))


def new_filings(submissions: dict, after: pd.Timestamp) -> dict[pd.Timestamp, str]:
    """Quarterly holdings reports for quarters after `after`: report date -> accession number (latest filing wins)."""
    recent = submissions["filings"]["recent"]
    rows = sorted(zip(recent["filingDate"], recent["form"], recent["reportDate"], recent["accessionNumber"]))
    return {
        pd.Timestamp(report): accession.replace("-", "")
        for _, form, report, accession in rows
        if form in ("NPORT-P", "NPORT-P/A") and report and pd.Timestamp(report) > after
    }


def parse_holdings(xml: bytes) -> pd.DataFrame:
    """Common stocks held by the fund: security_id (CUSIP, or ISIN for foreign companies), name, weight."""
    rows = []
    for node in ET.fromstring(xml).iterfind(".//n:invstOrSec", _NPORT):
        if node.findtext("n:assetCat", "", _NPORT) != "EC":
            continue
        cusip = node.findtext("n:cusip", "", _NPORT).strip()
        isin = node.find("n:identifiers/n:isin", _NPORT)
        security_id = cusip if cusip.strip("0") else (isin.get("value", "") if isin is not None else "")
        rows.append((security_id, node.findtext("n:name", "", _NPORT).strip(), float(node.findtext("n:valUSD", "0", _NPORT))))
    df = pd.DataFrame(rows, columns=["security_id", "name", "weight"])
    df["weight"] /= df["weight"].sum()
    return df


def parse_fails(blob: bytes) -> pd.DataFrame:
    """One SEC fails-to-deliver file: settlement_date, cusip, symbol, price (closing price of the day before)."""
    archive = zipfile.ZipFile(io.BytesIO(blob))
    text = io.TextIOWrapper(archive.open(archive.namelist()[0]), encoding="latin1")
    rows = [r for r in csv.reader(text, delimiter="|", quoting=csv.QUOTE_NONE) if len(r) == 6 and r[0].isdigit()]
    df = pd.DataFrame(rows, columns=["settlement_date", "cusip", "symbol", "quantity", "description", "price"])
    df["settlement_date"] = pd.to_datetime(df["settlement_date"], format="%Y%m%d")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df[["settlement_date", "cusip", "symbol", "price"]]


def _fails_urls() -> dict[str, str]:
    """File key such as '202611b' (second half of November 2026) -> URL, oldest first."""
    links = re.findall(r'href="([^"]*cnsfails(\d{6}[ab])[^"]*\.zip)"', _get(FAILS_PAGE_URL).decode("utf-8", "ignore"))
    return {key: url if url.startswith("http") else f"https://www.sec.gov{url}" for url, key in sorted(links, key=lambda x: x[1])}


def _download_fails(urls: list[str]) -> pd.DataFrame:
    with ThreadPoolExecutor(4) as pool:
        return pd.concat(pool.map(lambda url: parse_fails(_get(url)), urls), ignore_index=True)


def resolve_tickers(
    holdings: pd.DataFrame, known: dict[str, str], symbols: dict[str, str], listed: set[str], names: dict[str, str]
) -> pd.Series:
    """Ticker of each holding: by known id, then by the symbol the SEC reports for the CUSIP, then by company name."""
    by_plain = {_plain(t): t for t in listed}

    def resolve(row: pd.Series) -> str | None:
        if row["security_id"] in known:
            return known[row["security_id"]]
        symbol = symbols.get(row["security_id"])
        if symbol:
            return by_plain.get(_plain(symbol), symbol.replace(".", "-"))
        return names.get(_name_key(row["name"]))

    return holdings.apply(resolve, axis=1)


def find_renames(known: dict[str, str], symbols: dict[str, str], listed: set[str]) -> dict[str, str]:
    """Companies whose CUSIP now trades under another ticker (e.g. FB -> META)."""
    by_plain = {_plain(t): t for t in listed}
    taken = set(known.values())
    renames = {}
    for security_id, old in known.items():
        new = by_plain.get(_plain(symbols.get(security_id, "")))
        if new and new != old and old not in listed and new not in taken:
            renames[old] = new
    return renames


def _save(db_path: Path, table: str, df: pd.DataFrame, columns: str) -> None:
    con = _connect(db_path)
    try:
        con.register("_tmp_live", df)
        con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT {columns} FROM _tmp_live")
        con.unregister("_tmp_live")
    finally:
        con.close()


def update_index_members(db_path: Path = DEFAULT_DB_PATH, attempts: int = 3) -> IndexUpdate:
    """Read every holdings report newer than the reference files and store members, new companies and renames."""
    from quant_engine.sp500_history import load_reference_companies, load_reference_members, load_security_ids

    reference = load_reference_members()
    companies = load_reference_companies()
    known = load_security_ids()
    filings = new_filings(json.loads(_get(SPY_SUBMISSIONS_URL, attempts)), reference["snapshot_date"].max())
    constituents = fetch_sp500_plus_global_constituents().set_index("ticker")
    sec = json.loads(_get(SEC_TICKERS_URL)).values()
    ciks = {str(e["ticker"]).upper().replace(".", "-"): int(e["cik_str"]) for e in sec}
    listed = set(constituents.index)
    names = {_name_key(e["title"]): t for e in sec if (t := str(e["ticker"]).upper().replace(".", "-")) in listed}
    names |= {_name_key(n): t for t, n in constituents["name"].dropna().items() if n}
    fails = _download_fails(list(_fails_urls().values())[-3:])
    symbols = dict(zip(fails["cusip"], fails["symbol"]))  # the latest symbol wins

    snapshots, titles, unmapped = [], {}, set()
    for report_date, accession in sorted(filings.items()):
        holdings = parse_holdings(_get(SPY_FILING_URL.format(accession=accession)))
        holdings["ticker"] = resolve_tickers(holdings, known, symbols, listed, names)
        mapped = holdings.dropna(subset=["ticker"])
        if len(holdings) < _MIN_HOLDINGS or len(mapped) < _MIN_MAPPED * len(holdings):
            raise RuntimeError(f"Holdings of {report_date.date()} look incomplete: {len(mapped)} of {len(holdings)} identified.")
        unmapped |= set(holdings.loc[holdings["ticker"].isna(), "name"])
        titles.update(zip(mapped["ticker"], mapped["name"]))
        snapshots.append(mapped.groupby("ticker", as_index=False)["weight"].sum().assign(snapshot_date=report_date))

    renames = find_renames(known, symbols, listed)
    members = pd.concat(snapshots) if snapshots else reference.iloc[0:0]
    added = sorted(set(members["ticker"]) - set(companies["ticker"]))
    live_companies = pd.DataFrame(
        {
            "ticker": added,
            "name": [titles[t] for t in added],
            "sector": [constituents["sector"].get(t, "Unknown") for t in added],
            "cik": pd.array([ciks.get(t) for t in added], dtype="Int64"),
        }
    )
    _save(db_path, MEMBERS_TABLE, members, "snapshot_date::DATE AS snapshot_date, ticker::VARCHAR AS ticker, weight::DOUBLE AS weight")
    _save(db_path, COMPANIES_TABLE, live_companies, "ticker::VARCHAR AS ticker, name::VARCHAR AS name, sector::VARCHAR AS sector, cik::BIGINT AS cik")
    _save(
        db_path,
        RENAMES_TABLE,
        pd.DataFrame({"old_ticker": list(renames), "new_ticker": list(renames.values())}),
        "old_ticker::VARCHAR AS old_ticker, new_ticker::VARCHAR AS new_ticker",
    )
    latest = max([reference["snapshot_date"].max(), *filings])
    print(f"[INDEX] Latest members: {latest.date()} | new lists: {len(filings)} | new companies: {added} | renames: {renames}")
    if unmapped:
        print(f"[INDEX] Warning: could not identify {sorted(unmapped)}.")
    return IndexUpdate(latest, len(filings), renames, tuple(sorted(unmapped)))


def ensure_index_members(db_path: Path = DEFAULT_DB_PATH, force: bool = False) -> str | None:
    """Update the list of members at most once a day (once an hour after a failure). Returns the error, if any.

    A failed update is not fatal: the last known list is still valid, and the dashboard warns when it gets old.
    """
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    planned = read_live(CHECK_TABLE, db_path)
    if not force and planned is not None and now < planned["next_check"].iloc[0]:
        return None
    error = None
    try:
        update_index_members(db_path, attempts=3 if force else 1)  # the daily check must not hold up the page
    except Exception as exc:  # network errors, or a filing in a format we do not recognise
        error = f"{type(exc).__name__}: {exc}"
        print(f"[INDEX] Warning: the list of members could not be updated ({error}).")
    next_check = now + pd.Timedelta(hours=1 if error else 24)
    _save(db_path, CHECK_TABLE, pd.DataFrame({"next_check": [next_check]}), "next_check::TIMESTAMP AS next_check")
    return error


def splice(reference: pd.Series, source: pd.Series) -> pd.Series:
    """Continue `reference` with the returns of `source` after its last date."""
    reference, source = reference.dropna(), source.dropna()
    if reference.empty:
        return source
    before, after = source[source.index <= reference.index[-1]], source[source.index > reference.index[-1]]
    if after.empty:
        return after
    anchor = before.iloc[-1] if len(before) else after.iloc[0]
    return after * (reference.iloc[-1] / anchor)


def same_company(reference: pd.Series, source: pd.Series) -> bool:
    """Tickers get reused: accept a download only if its recent returns match the ones already stored."""
    both = pd.concat([reference, source], axis=1, join="inner").dropna().iloc[-60:].pct_change().dropna()
    return len(both) >= 20 and float((both.iloc[:, 0] - both.iloc[:, 1]).abs().median()) < 0.001


def closes_from_fails(
    fails: pd.DataFrame, ticker: str, security_ids: set[str], calendar: pd.DatetimeIndex, member_until: pd.Timestamp
) -> pd.Series:
    """Daily closes of one company from the SEC files. After it leaves the index, they end when its fails dry up."""
    rows = fails[(fails["cusip"].isin(security_ids) | (fails["symbol"].map(_plain) == _plain(ticker))) & (fails["price"] > 0)]
    rows = rows.drop_duplicates("settlement_date", keep="last").sort_values("settlement_date")
    position = calendar.searchsorted(rows["settlement_date"]) - 1  # the price is the previous day's close
    closes = pd.Series(rows["price"].to_numpy()[position >= 0], index=calendar[position[position >= 0]])
    closes = closes[~closes.index.duplicated(keep="last")]
    long_gap = np.diff(calendar.get_indexer(closes.index)) > _MAX_FAILS_GAP_DAYS
    gaps = np.flatnonzero(long_gap & (closes.index[:-1] >= member_until - pd.Timedelta(days=5)))
    return closes.iloc[: gaps[0] + 1] if len(gaps) else closes


def update_departed_members(calendar: pd.DatetimeIndex, covered: set[str], db_path: Path = DEFAULT_DB_PATH) -> dict[str, int | None]:
    """Store prices, after the reference files end, of members the app no longer downloads because they left the index.

    Yahoo drops delisted companies, so their last prices come from the SEC fails-to-deliver files. Those closes carry
    no dividends. Returns their SEC company ids (None if unknown), to keep their fundamentals current too.
    """
    from quant_engine.sp500_history import load_companies, load_members, load_reference_prices, load_security_ids

    members, companies = load_members(db_path), load_companies(db_path)
    reference = load_reference_prices(db_path)
    built = reference.index[-1]
    recent = members[members["snapshot_date"] >= load_members(None)["snapshot_date"].max()]
    departed = sorted(
        t for t in set(recent["ticker"]) - covered
        if t not in reference.columns or reference[t].last_valid_index() >= built - pd.Timedelta(days=10)
    )
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    found: dict[str, pd.Series] = {}
    if departed:
        raw = yf.download(departed, start="2015-01-01", auto_adjust=True, progress=False, threads=True)
        close = raw["Close"] if not raw.empty else pd.DataFrame()
        for ticker in departed:
            source = close[ticker].dropna() if ticker in close.columns else empty
            known = reference[ticker] if ticker in reference.columns else empty
            if len(source) and (known.empty or same_company(known, source)):
                found[ticker] = splice(known, source)

    missing = [t for t in departed if t not in found]
    if missing and calendar[-1] > built:
        first = f"{built - pd.Timedelta(days=20):%Y%m}"
        fails = _download_fails([url for key, url in _fails_urls().items() if key[:6] >= first])
        ids = pd.Series(load_security_ids()).reset_index().set_axis(["security_id", "ticker"], axis=1)
        last_seen = members.groupby("ticker")["snapshot_date"].max()
        for ticker in missing:
            own_ids = set(ids.loc[ids["ticker"] == ticker, "security_id"])
            source = closes_from_fails(fails, ticker, own_ids, calendar, last_seen[ticker])
            found[ticker] = splice(reference[ticker] if ticker in reference.columns else empty, source)

    rows = [pd.DataFrame({"trade_date": s.index, "ticker": t, "adj_close": s.to_numpy(dtype=float)}) for t, s in found.items()]
    table = pd.concat(rows) if rows else pd.DataFrame({"trade_date": pd.to_datetime([]), "ticker": [], "adj_close": []})
    _save(db_path, PRICES_TABLE, table, "trade_date::DATE AS trade_date, ticker::VARCHAR AS ticker, adj_close::DOUBLE AS adj_close")
    if departed:
        print(f"[INDEX] Members that left since {built.date()}: {departed} | from SEC files: {missing}")
    cik = companies.dropna(subset=["cik"]).set_index("ticker")["cik"]
    return {t: int(cik[t]) if t in cik.index else None for t in departed}


def read_live(table: str, db_path: Path | None) -> pd.DataFrame | None:
    """A table written by this module, or None when it has not been downloaded yet."""
    if db_path is None or missing_tables((table,), db_path):
        return None
    con = _connect(db_path)
    try:
        return con.execute(f"SELECT * FROM {table}").df()
    finally:
        con.close()
