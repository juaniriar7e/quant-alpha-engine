"""Paper orders follow the V7 backtest, use current data and are never duplicated."""

from __future__ import annotations

import io
import urllib.error
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from quant_engine import alpaca_paper, bootstrap, data, sp500_v7_pit, v7
from quant_engine.backtest import _month_end_trading_dates
from quant_engine.market_calendar import SESSION, is_last_session_of_month, last_completed_session
from quant_engine.schemas import FULL_UNIVERSE
from quant_engine.sp500_edgar import SP500_FUNDAMENTALS_TABLE
from quant_engine.storage import load_macro_wide, read_wide, save_macro_to_duckdb


@pytest.mark.parametrize(
    ("now", "session"),
    [
        ("2026-12-28 15:00", "2026-12-24"),  # Monday, market open: Friday was Christmas
        ("2026-12-28 17:00", "2026-12-28"),
        ("2026-12-27 12:00", "2026-12-24"),
        ("2027-01-01 17:00", "2026-12-31"),
        ("2022-01-02 12:00", "2021-12-31"),  # New Year on a Saturday is not moved to Friday
    ],
)
def test_last_completed_session(now: str, session: str) -> None:
    assert last_completed_session(pd.Timestamp(now, tz="America/New_York").tz_convert("UTC")) == pd.Timestamp(session)


def test_month_only_ends_on_its_last_session() -> None:
    assert is_last_session_of_month(pd.Timestamp("2024-03-28"))  # the 29th was Good Friday
    assert is_last_session_of_month(pd.Timestamp("2021-05-28"))  # the 31st was Memorial Day
    assert not is_last_session_of_month(pd.Timestamp("2026-12-24"))
    days = pd.bdate_range("2026-11-02", "2026-12-24")
    assert _month_end_trading_dates(days, complete_only=True) == {pd.Timestamp("2026-11-30")}
    assert pd.Timestamp("2026-12-24") in _month_end_trading_dates(days)


@pytest.fixture
def market(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, pd.DataFrame]:
    """Synthetic ETFs and an index of 90 companies, plus one outside it that looks far better."""
    days = pd.date_range("2023-01-03", "2026-12-24", freq=SESSION)
    rng = np.random.default_rng(3)
    index = [f"T{i:02d}" for i in range(90)]
    names = [*index, "OUTSIDE"]

    def walk(means: dict[str, float], vol: float) -> pd.DataFrame:
        return pd.DataFrame({t: 100 * np.cumprod(1 + rng.normal(m, vol, len(days))) for t, m in means.items()}, index=days)

    fund = pd.DataFrame(
        {
            "ticker": np.repeat(names, 4),
            "filed_date": [days[5], days[250], days[500], days[750]] * len(names),
            "period_end": [days[0], days[230], days[480], days[730]] * len(names),
            "form": "10-Q",
            **{c: rng.uniform(0.1, 0.4, 4 * len(names)) for c in ("operating_margin", "roa", "equity_ratio")},
        }
    )
    world = {
        "etf": walk(dict.fromkeys(FULL_UNIVERSE, 0.0004), 0.008),
        "stocks": walk(dict.fromkeys(index, 0.0005) | {"OUTSIDE": 0.005}, 0.012),
        "macro": pd.DataFrame({"VIXCLS": rng.uniform(12, 40, len(days))}, index=days),
    }
    companies = pd.DataFrame({"ticker": names, "name": names, "sector": [f"S{i % 9}" for i in range(len(names))], "cik": range(len(names))})
    members = pd.DataFrame({"snapshot_date": days[0], "ticker": index, "weight": 1.0 / len(index)})
    monkeypatch.setattr(v7, "load_prices_wide", lambda: world["etf"])
    monkeypatch.setattr(v7, "load_history_prices", lambda: world["stocks"])
    monkeypatch.setattr(sp500_v7_pit, "load_history_fundamentals", lambda: fund)
    monkeypatch.setattr(sp500_v7_pit, "load_members", lambda: members)
    monkeypatch.setattr(sp500_v7_pit, "load_companies", lambda: companies)
    for module in (v7, alpaca_paper):
        monkeypatch.setattr(module, "load_macro_wide", lambda: world["macro"])
    monkeypatch.setattr(alpaca_paper, "last_completed_session", lambda *_: world["etf"].index[-1])
    monkeypatch.chdir(tmp_path)  # no recorded signals
    return world


def test_v7_is_the_etf_engine_plus_the_stock_book(market: dict[str, pd.DataFrame]) -> None:
    run = v7.run_v7()
    parts = run.returns
    assert np.allclose(parts["V7"], 0.6 * parts["V7_ETF_Engine"] + 0.4 * parts["V7_Stock_Book"])
    stocks = {t: w for t, w in run.target_weights.items() if t.startswith("T")}
    assert len(stocks) == sp500_v7_pit.N_STOCKS and np.isclose(sum(stocks.values()), 0.4)
    assert np.isclose(sum(run.target_weights.values()), 1.0) and "OUTSIDE" not in run.target_weights
    assert run.last_signal == pd.Timestamp("2026-11-30")  # December is not over


def test_orders_earn_what_the_backtest_earns(market: dict[str, pd.DataFrame]) -> None:
    """Weights computed with data up to a day must give the backtest's return of the next day, minus trading costs."""
    full = v7.run_v7().returns["V7"]
    prices = pd.concat([market["etf"], market["stocks"]], axis=1)
    whole = dict(market)
    month_end, mid_month = pd.Timestamp("2026-09-30"), pd.Timestamp("2026-10-14")
    for day in (month_end, mid_month):
        market.update({k: df.loc[:day] for k, df in whole.items()})
        as_of, weights = alpaca_paper.compute_target_weights()
        assert as_of == str(day.date()) and np.isclose(sum(weights.values()), 1.0)
        following = prices.index[prices.index.get_loc(day) + 1]
        change = prices.loc[following] / prices.loc[day] - 1.0
        cost = sum(w * change[t] for t, w in weights.items()) - full[following]
        assert 0 < cost < 0.002 if day == month_end else abs(cost) < 1e-6


def test_a_recorded_signal_survives_corrected_data(market: dict[str, pd.DataFrame]) -> None:
    """A price corrected later must not change the stocks that the account already holds."""
    path = Path("signals.csv")
    run = v7.run_v7()
    v7.record_signal(run, path)
    v7.record_signal(run, path)
    chosen = run.stocks.portfolio.holdings[run.last_signal]
    assert v7.read_signals(path, None) == {run.last_signal: chosen}  # once

    corrected = market["stocks"].copy()
    corrected.loc[:"2026-06-30", chosen[:10]] *= 3.0  # their momentum collapses
    book = sp500_v7_pit.run_stock_book(corrected)
    assert set(book.portfolio.holdings[run.last_signal]) != set(chosen)
    book = sp500_v7_pit.run_stock_book(corrected, v7.read_signals(path, None))
    assert book.portfolio.holdings[run.last_signal] == chosen
    with pytest.raises(RuntimeError, match=f"no prices for {min(chosen)}"):
        sp500_v7_pit.run_stock_book(corrected.drop(columns=min(chosen)), v7.read_signals(path, None))


def test_a_company_that_stops_trading_is_not_ordered(market: dict[str, pd.DataFrame]) -> None:
    before = v7.run_v7().target_weights
    bought = max((t for t in before if t.startswith("T")), key=before.__getitem__)
    market["stocks"] = market["stocks"].copy()
    market["stocks"].loc["2026-12-10":, bought] = np.nan
    after = v7.run_v7().target_weights
    assert bought not in after and np.isclose(sum(after.values()), 1.0)
    assert after["SHY"] > before.get("SHY", 0.0) + 0.005  # its money waits there until the next signal


def test_orders_need_current_prices_and_vix(market: dict[str, pd.DataFrame], monkeypatch: pytest.MonkeyPatch) -> None:
    run = v7.run_v7()
    vix = market["macro"]
    market["macro"] = vix.iloc[:-10]
    with pytest.raises(RuntimeError, match="VIX"):
        alpaca_paper.compute_target_weights(run)
    market["macro"] = vix
    monkeypatch.setattr(alpaca_paper, "last_completed_session", lambda *_: pd.Timestamp("2026-12-30"))
    with pytest.raises(RuntimeError, match="Prices end on 2026-12-24"):
        alpaca_paper.compute_target_weights(run)


def test_stock_and_etf_prices_must_cover_the_same_days(market: dict[str, pd.DataFrame]) -> None:
    whole = market["etf"]
    market["etf"] = whole.drop(whole.index[-30])
    with pytest.raises(RuntimeError, match="no ETF prices on 1 days"):
        v7.run_v7()
    market["etf"] = whole.iloc[:-1]
    with pytest.raises(RuntimeError, match="press Refresh V7"):
        v7.run_v7()


def test_inputs_are_downloaded_again_unless_they_are_current(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db, refreshed = tmp_path / "q.duckdb", []
    monkeypatch.setattr(bootstrap, "last_completed_session", lambda: pd.Timestamp("2026-12-24"))
    monkeypatch.setattr(bootstrap, "ensure_v7_inputs", lambda _db: refreshed.append(True))

    def store(etf: str, stocks: str, covered: str) -> int:
        with duckdb.connect(str(db)) as con:
            con.execute(f"CREATE OR REPLACE TABLE market_prices_daily AS SELECT DATE '{etf}' AS trade_date")
            con.execute(f"CREATE OR REPLACE TABLE sp500_prices_daily AS SELECT DATE '{stocks}' AS trade_date")
            con.execute("CREATE OR REPLACE TABLE sp500_constituents AS SELECT 'A' AS ticker")
            con.execute(f"CREATE OR REPLACE TABLE {SP500_FUNDAMENTALS_TABLE} AS SELECT '{covered}' AS ticker")
        refreshed.clear()
        bootstrap.ensure_order_inputs(db)
        return len(refreshed)

    assert store("2026-12-24", "2026-12-24", "A") == 0
    assert store("2026-12-23", "2026-12-24", "A") == store("2026-12-24", "2026-12-23", "A") == 1
    assert store("2026-12-24", "2026-12-24", "B") == 1  # an interrupted download of the SEC data


def _order(symbol: str, side: str) -> dict:
    return {"symbol": symbol, "side": side, "notional": 100.0}


def test_nothing_is_submitted_while_orders_are_open(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(alpaca_paper, "_alpaca_request", lambda method, path, **_k: calls.append(method) or [{"symbol": "BRK.B"}])
    with pytest.raises(RuntimeError, match=r"1 orders are still open at Alpaca \(BRK-B\)"):
        alpaca_paper.rebalance_paper_account(execute=True)
    assert calls == ["GET"]


@pytest.mark.parametrize(
    ("rejected", "expected"),
    [("AAA", ["FAILED", "SUBMITTED", "SKIPPED", "SKIPPED"]), ("CCC", ["SUBMITTED", "SUBMITTED", "FAILED", "SUBMITTED"])],
)
def test_a_failed_order_is_reported_and_never_leaves_leverage(
    monkeypatch: pytest.MonkeyPatch, rejected: str, expected: list[str]
) -> None:
    def fake(_method: str, _path: str, base_url: str = "", body: dict | None = None) -> dict:
        if body["symbol"] == rejected:
            raise urllib.error.HTTPError("", 403, "Forbidden", None, io.BytesIO(b'{"message":"insufficient qty"}'))
        return {"id": "1"}

    monkeypatch.setattr(alpaca_paper, "_alpaca_request", fake)
    orders = [_order("AAA", "sell"), _order("BBB", "sell"), _order("CCC", "buy"), _order("DDD", "buy")]
    results = alpaca_paper.submit_paper_rebalance(orders, dry_run=False)
    assert [r["status"] for r in results] == expected
    assert "insufficient qty" in next(r["reason"] for r in results if r["status"] == "FAILED")


def test_a_partial_macro_download_keeps_what_is_stored(tmp_path: Path) -> None:
    db = tmp_path / "q.duckdb"

    def save(*rows: tuple[str, str, float]) -> None:
        save_macro_to_duckdb(pd.DataFrame(rows, columns=["obs_date", "series_id", "value"]), db)

    save(("2026-12-22", "VIXCLS", 15.0), ("2023-12-26", "BAMLH0A0HYM2", 3.4))
    save(("2026-12-22", "VIXCLS", 16.0), ("2026-12-23", "VIXCLS", 17.0))  # one revised value, and no spread
    wide = load_macro_wide(db)
    assert wide["VIXCLS"].dropna().tolist() == [16.0, 17.0]
    assert wide["BAMLH0A0HYM2"].iloc[0] == 3.4


def _fake_yahoo(monkeypatch: pytest.MonkeyPatch, answers: list[set[str]]) -> list[list[str]]:
    """Yahoo returns prices only for the tickers in each answer. Returns the list of requests, filled as they arrive."""
    requests: list[list[str]] = []

    def download(tickers: list[str], **_kwargs: object) -> pd.DataFrame:
        requests.append(list(tickers))
        answer = answers[min(len(requests), len(answers)) - 1]
        columns = pd.MultiIndex.from_product([["Close", "Volume"], tickers])
        raw = pd.DataFrame(1.0, index=pd.bdate_range("2026-12-01", periods=3), columns=columns)
        for ticker in set(tickers) - answer:
            raw[("Close", ticker)] = np.nan
        return raw

    monkeypatch.setattr(data.yf, "download", download)
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    return requests


def test_tickers_that_yahoo_skips_are_requested_again(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _fake_yahoo(monkeypatch, [{"SPY", "SHY"}, {"XLP"}])
    prices = data.fetch_etf_prices(("SPY", "SHY", "XLP"))
    assert requests == [["SPY", "SHY", "XLP"], ["XLP"]]  # only the one that was skipped
    assert prices.groupby("ticker").size().to_dict() == {"SPY": 3, "SHY": 3, "XLP": 3}


def test_a_partial_price_download_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _fake_yahoo(monkeypatch, [{"SPY"}])
    with pytest.raises(RuntimeError, match="no prices for SHY"):
        data.fetch_etf_prices(("SPY", "SHY"))
    assert len(requests) == 3


def test_read_wide_equals_pivot() -> None:
    long = pd.DataFrame(
        {"trade_date": ["2026-01-05", "2026-01-02", "2026-01-05"], "ticker": ["B", "A", "A"], "adj_close": [3.0, 1.0, 2.0]}
    )
    with duckdb.connect() as con:
        con.register("prices", long)
        wide = read_wide(con, "prices")
    assert wide.columns.tolist() == ["A", "B"] and wide.index.tolist() == list(pd.to_datetime(["2026-01-02", "2026-01-05"]))
    assert np.array_equal(wide.to_numpy(), [[1.0, np.nan], [2.0, 3.0]], equal_nan=True)
