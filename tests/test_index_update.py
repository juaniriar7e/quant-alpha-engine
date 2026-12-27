"""The index list updates itself, companies that leave keep their history, and V4 never picks stocks in hindsight."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_engine import alpaca_paper, index_update as iu, sp500_history as history
from quant_engine.edgar_client import HINDSIGHT_UNIVERSE


def _nport(holdings: list[tuple[str, str, str, float]]) -> bytes:
    """(name, cusip, isin, value) -> holdings report as the SEC publishes it."""
    rows = "".join(
        f"<invstOrSec><name>{n}</name><cusip>{c}</cusip><identifiers><isin value='{i}'/></identifiers>"
        f"<valUSD>{v}</valUSD><assetCat>EC</assetCat></invstOrSec>"
        for n, c, i, v in holdings
    )
    future = "<invstOrSec><name>S&amp;P500 EMINI</name><cusip>N/A</cusip><valUSD>9</valUSD><assetCat>DE</assetCat></invstOrSec>"
    return f'<edgarSubmission xmlns="http://www.sec.gov/edgar/nport"><x>{rows}{future}</x></edgarSubmission>'.encode()


def _fails(rows: list[tuple[str, str, str, float]]) -> bytes:
    text = "SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE\n"
    text += "".join(f"{d}|{c}|{s}|10|NAME|{p}\n" for d, c, s, p in rows) + "Trailer record count 1\n"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("cnsfails.txt", text)
    return out.getvalue()


def test_holdings_use_isin_for_foreign_companies_and_skip_futures() -> None:
    df = iu.parse_holdings(_nport([("Apple Inc", "037833100", "US0378331005", 3.0), ("Linde PLC", "000000000", "IE000S9YS762", 1.0)]))
    assert df["security_id"].tolist() == ["037833100", "IE000S9YS762"]
    assert df["weight"].tolist() == [0.75, 0.25]


def test_only_newer_filings_are_read_and_amendments_win() -> None:
    recent = {
        "form": ["NPORT-P/A", "NPORT-P", "NPORT-P", "485BPOS"],
        "filingDate": ["2027-03-10", "2027-02-25", "2026-11-25", "2027-01-20"],
        "reportDate": ["2026-12-31", "2026-12-31", "2026-09-30", ""],
        "accessionNumber": ["0-0-3", "0-0-2", "0-0-1", "0-0-4"],
    }
    found = iu.new_filings({"filings": {"recent": recent}}, pd.Timestamp("2026-09-30"))
    assert found == {pd.Timestamp("2026-12-31"): "003"}


def test_tickers_come_from_known_ids_then_symbols_then_names() -> None:
    holdings = pd.DataFrame(
        {
            "security_id": ["A1", "B2", "C3", "D4", "E5"],
            "name": ["Known Inc", "Berkshire Hathaway Inc", "CRH PLC", "Left Again Corp", "Nobody Knows Ltd"],
        }
    )
    got = iu.resolve_tickers(holdings, {"A1": "KNWN"}, {"B2": "BRKB", "D4": "LEFT"}, {"BRK-B", "CRH"}, {iu._name_key("CRH plc"): "CRH"})
    assert got.tolist()[:4] == ["KNWN", "BRK-B", "CRH", "LEFT"]
    assert got.isna().tolist() == [False] * 4 + [True]


def test_renames_follow_the_cusip() -> None:
    known = {"30303M102": "FB", "2": "KEEP", "3": "GONE", "4": "OTHER"}
    symbols = {"30303M102": "META", "2": "NEWK", "3": "GONEXXXX", "4": "KEEP"}
    # KEEP is still listed, GONE was delisted, and OTHER cannot take the ticker of another company.
    assert iu.find_renames(known, symbols, {"META", "KEEP", "NEWK"}) == {"FB": "META"}


def test_prices_continue_with_the_returns_of_the_new_source() -> None:
    days = pd.bdate_range("2026-01-01", periods=6)
    reference = pd.Series([50.0, 55.0, 60.0], index=days[:3])
    source = pd.Series([100.0, 110.0, 120.0, 132.0, 66.0], index=days[:5])
    assert iu.splice(reference, source).round(6).tolist() == [66.0, 33.0]
    assert iu.splice(reference, source.iloc[:3]).empty


def test_reused_ticker_is_not_the_same_company() -> None:
    days = pd.bdate_range("2026-01-01", periods=80)
    rng = np.random.default_rng(1)
    a, b = (pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, 80)), index=days) for _ in range(2))
    assert iu.same_company(a, a * 0.37)  # same returns, other dividend adjustment
    assert not iu.same_company(a, b)


def test_sec_closes_are_dated_the_day_before_and_stop_after_the_delisting() -> None:
    calendar = pd.bdate_range("2026-01-01", periods=80)
    rows = pd.DataFrame(
        {
            "settlement_date": [calendar[1], calendar[2], calendar[60]],
            "cusip": ["X", "X", "other"],
            "symbol": ["ABC", "ABC", "ABC"],  # the ticker is reused by another company 58 days later
            "price": [10.0, 11.0, 500.0],
        }
    )
    closes = iu.closes_from_fails(rows, "ABC", {"X"}, calendar, member_until=calendar[0])
    assert closes.to_dict() == {calendar[0]: 10.0, calendar[1]: 11.0}


NEW, LATER = pd.Timestamp("2026-12-31"), pd.bdate_range("2027-01-04", periods=5)


@pytest.fixture
def sec(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    """A fake SEC where one quarter has passed: 3M left the index, Newco joined, and Apple trades as FRUIT."""
    ids = pd.Series(history.load_security_ids())
    snapshot = history.load_reference_members().query("snapshot_date == snapshot_date.max()").set_index("ticker")["weight"]
    held = ids[ids.isin(snapshot.index) & (ids != "MMM")].drop_duplicates()
    holdings = [(t, i, i, snapshot[t]) if len(i) == 9 else (t, "000000000", i, snapshot[t]) for i, t in held.items()]
    apple, mmm = ids[ids == "AAPL"].index[0], ids[ids == "MMM"].index[0]
    fails = [("20270104", apple, "FRUIT", 1.0), ("20270104", "NEWCO0000", "NEWCO", 1.0)]
    pages = {
        "submissions": json.dumps(
            {"filings": {"recent": {"form": ["NPORT-P"], "filingDate": ["2027-02-25"], "reportDate": ["2026-12-31"], "accessionNumber": ["1"]}}}
        ).encode(),
        "primary_doc": _nport([*holdings, ("Newco Inc", "NEWCO0000", "", 0.001)]),
        "company_tickers": json.dumps({"0": {"ticker": "NEWCO", "cik_str": 77, "title": "NEWCO INC"}}).encode(),
        "fails-deliver-data": b'<a href="/files/cnsfails202612b.zip">x</a><a href="/files/cnsfails202701a.zip">x</a>',
        "cnsfails202612b": _fails([("20261224", mmm, "MMM", 200.0)]),
        "cnsfails202701a": _fails([*fails, (f"{LATER[1]:%Y%m%d}", mmm, "MMM", 220.0), (f"{LATER[4]:%Y%m%d}", mmm, "MMM", 230.0)]),
    }
    listed = pd.DataFrame({"ticker": [*(set(snapshot.index) - {"MMM", "AAPL"}), "FRUIT", "NEWCO"]}).assign(sector="Energy", name="")
    monkeypatch.setattr(iu, "fetch_sp500_plus_global_constituents", lambda: listed)
    monkeypatch.setattr(iu, "_get", lambda url, attempts=3: next(v for k, v in pages.items() if k in url))
    return pages


def test_new_list_is_loaded_without_touching_the_past(sec: dict[str, bytes], tmp_path: Path) -> None:
    db = tmp_path / "q.duckdb"
    before = history.load_members(db)
    assert iu.ensure_index_members(db) is None
    members, companies = history.load_members(db), history.load_companies(db)
    today = set(history.members_as_of(members, companies, NEW))
    assert {"NEWCO", "FRUIT"} <= today and not {"MMM", "AAPL"} & today
    assert "MMM" in history.members_as_of(members, companies, NEW - pd.Timedelta(days=1))
    past = members[members["snapshot_date"] < NEW]
    pd.testing.assert_frame_equal(past.assign(ticker=past["ticker"].replace("FRUIT", "AAPL")), before, check_dtype=False)
    assert companies.set_index("ticker").loc["NEWCO", ["sector", "cik"]].tolist() == ["Energy", 77]
    assert history.load_reference_prices(db)["FRUIT"].notna().any()
    assert "FRUIT" in history.v4_universe_as_of(history.load_largest_companies(db), NEW)


def test_companies_that_leave_keep_their_prices(
    sec: dict[str, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "q.duckdb"
    iu.update_index_members(db)
    monkeypatch.setattr(iu.yf, "download", lambda *_a, **_k: pd.DataFrame())  # Yahoo no longer has it
    reference = history.load_reference_prices(db)
    calendar = reference.index.union(LATER)
    app_table = pd.DataFrame({t: 1.0 for t in {*history.load_members(db)["ticker"], "NEWCO"} - {"MMM"}}, index=calendar)
    ciks = iu.update_departed_members(calendar, set(app_table.columns), db)
    assert ciks == {"MMM": 66740}
    monkeypatch.setattr(history, "load_sp500_prices_wide", lambda _db: app_table)
    prices = history.load_history_prices(db)["MMM"]
    assert np.isclose(prices[LATER[0]] / prices[reference.index[-1]], 1.10)
    assert np.isclose(prices[reference.index[-1]], reference["MMM"].iloc[-1])
    assert np.isclose(prices[LATER[1]], prices[LATER[0]])  # no fails that day: the last price is carried
    assert np.isclose(prices[LATER[3]] / prices[LATER[0]], 230 / 220)
    assert np.isnan(prices[LATER[4]])  # but not past the last trade


def test_the_sec_is_asked_once_a_day_and_an_error_is_not_fatal(
    sec: dict[str, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, calls = tmp_path / "q.duckdb", []
    real = iu.update_index_members
    monkeypatch.setattr(iu, "update_index_members", lambda *a, **k: calls.append(1) or real(*a, **k))
    iu.ensure_index_members(db)
    iu.ensure_index_members(db)
    assert len(calls) == 1
    sec["primary_doc"] = _nport([("Apple Inc", "037833100", "", 1.0)])  # a truncated or changed file
    assert "look incomplete" in (iu.ensure_index_members(db, force=True) or "")
    assert history.load_members(db)["snapshot_date"].max() == NEW  # the last good list stays
    wait = iu.read_live(iu.CHECK_TABLE, db)["next_check"].iloc[0] - pd.Timestamp.now(tz="UTC").tz_localize(None)
    assert pd.Timedelta(minutes=55) < wait <= pd.Timedelta(hours=1)


# --- V4 universe -----------------------------------------------------------------------------------------------------


def test_v4_universe_is_the_largest_companies_of_each_date() -> None:
    largest = history.load_largest_companies(None)
    for date in pd.date_range("2011-01-31", "2026-12-31", freq="ME"):
        universe = history.v4_universe_as_of(largest, date)
        assert len(universe) == len(set(universe)) == history.V4_UNIVERSE_SIZE
        assert not {"GOOG", "GOOGL"} <= set(universe)
    start = set(history.v4_universe_as_of(largest, pd.Timestamp("2011-02-28")))
    assert {"XOM", "GE", "IBM", "INTC", "C"} - start == {"C"}
    assert not {"NVDA", "META", "LLY", "COST", "CAT"} & start  # winners of the hand-picked list came later
    assert len(set(HINDSIGHT_UNIVERSE) - start) >= 8


def test_v4_universe_never_looks_ahead() -> None:
    largest = history.load_largest_companies(None)
    for date in largest["snapshot_date"].unique()[1:]:
        day_before = date - pd.Timedelta(days=1)
        known = largest[largest["snapshot_date"] < date]
        assert history.v4_universe_as_of(largest, day_before) == history.v4_universe_as_of(known, day_before)


def test_live_v4_orders_only_buy_companies_of_the_current_universe(monkeypatch: pytest.MonkeyPatch) -> None:
    days = pd.bdate_range("2025-01-01", "2026-12-24")
    rng = np.random.default_rng(3)
    universe = history.v4_universe_as_of(history.load_largest_companies(None), days[-1])
    outsiders = ["CAT", "HON", "GE"]
    drift = {t: 0.0005 for t in universe} | {t: 0.005 for t in outsiders}  # outsiders look far better
    px = pd.DataFrame({t: 100 * np.cumprod(1 + rng.normal(m, 0.01, len(days))) for t, m in drift.items()}, index=days)
    fund = pd.DataFrame(
        {"ticker": list(drift), "filed_date": days[-30], "period_end": days[-60], "form": "10-Q", "operating_margin": 0.2, "roa": 0.1, "equity_ratio": 0.5}
    )
    etf = pd.DataFrame(1.0, index=days, columns=["SPY"])
    monkeypatch.setattr(alpaca_paper, "load_prices_wide", lambda: etf)
    monkeypatch.setattr(alpaca_paper, "load_macro_wide", lambda: None)
    monkeypatch.setattr(alpaca_paper, "compute_target_weights_as_of", lambda *_a: type("S", (), {"weights": {"SPY": 1.0}}))
    monkeypatch.setattr(alpaca_paper, "load_equity_prices_wide", lambda: px)
    monkeypatch.setattr(alpaca_paper, "load_v4_fundamentals", lambda: fund)
    monkeypatch.setattr(alpaca_paper, "load_largest_companies", lambda: history.load_largest_companies(None))
    _, weights = alpaca_paper.compute_v4_target_weights("combined")
    stocks = set(weights) - {"SPY", "SHY"}
    assert stocks and stocks <= set(universe)
    assert np.isclose(sum(weights.values()), 1.0)


def test_share_classes_use_the_broker_symbol(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict] = []

    def fake(method: str, path: str, base_url: str = "", body: dict | None = None):
        if method == "POST":
            sent.append(body)
            return {"id": "1"}
        return {"equity": "1000"} if path.endswith("account") else [{"symbol": "BRK.B", "market_value": "100"}]

    monkeypatch.setattr(alpaca_paper, "_alpaca_request", fake)
    equity, _, held = alpaca_paper.fetch_alpaca_account_and_positions()
    assert held == {"BRK-B": 100.0}
    orders = alpaca_paper.build_safe_rebalance_orders({"BRK-B": 0.5}, equity, held)
    assert [(o["side"], o["notional"]) for o in orders] == [("buy", 400.0)]  # one position, not two
    alpaca_paper.submit_paper_rebalance(orders, dry_run=False)
    assert sent[0]["symbol"] == "BRK.B"
