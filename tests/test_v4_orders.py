"""Paper orders follow the V4 backtest, use current data and are never duplicated."""

from __future__ import annotations

import io
import urllib.error
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from quant_engine import alpaca_paper, bootstrap, data, ml_alpha, sp500_history as history
from quant_engine.backtest import _month_end_trading_dates
from quant_engine.market_calendar import SESSION, is_last_session_of_month, last_completed_session
from quant_engine.schemas import FULL_UNIVERSE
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
def market(monkeypatch: pytest.MonkeyPatch) -> dict[str, pd.DataFrame]:
    """Synthetic prices for the real V4 universe, plus companies outside it that look far better."""
    days = pd.date_range("2023-01-03", "2026-12-24", freq=SESSION)
    rng = np.random.default_rng(3)
    largest = history.load_largest_companies(None)
    recent = [d for d in largest["snapshot_date"].unique() if d >= pd.Timestamp("2022-06-01")]
    inside = {t for d in recent for t in history.v4_universe_as_of(largest, d)}
    outside = {"CAT", "HON", "GE"} - inside
    drift = dict.fromkeys(sorted(inside), 0.0005) | dict.fromkeys(sorted(outside), 0.005)

    def walk(means: dict[str, float], vol: float) -> pd.DataFrame:
        return pd.DataFrame({t: 100 * np.cumprod(1 + rng.normal(m, vol, len(days))) for t, m in means.items()}, index=days)

    stocks = walk(drift, 0.012)
    fund = pd.DataFrame(
        {"ticker": list(drift), "filed_date": days[5], "period_end": days[0], "form": "10-Q", "operating_margin": 0.2, "roa": 0.1, "equity_ratio": 0.5}
    )
    world = {
        "etf": walk(dict.fromkeys(FULL_UNIVERSE, 0.0004), 0.008),
        "stocks": stocks,
        "macro": pd.DataFrame({"VIXCLS": rng.uniform(12, 40, len(days))}, index=days),
        "outside": outside,
    }
    for module in (ml_alpha, alpaca_paper):
        monkeypatch.setattr(module, "load_prices_wide", lambda: world["etf"])
        monkeypatch.setattr(module, "load_macro_wide", lambda: world["macro"])
    monkeypatch.setattr(ml_alpha, "load_equity_prices_wide", lambda: world["stocks"])
    monkeypatch.setattr(ml_alpha, "load_v4_fundamentals", lambda: fund)
    monkeypatch.setattr(ml_alpha, "load_largest_companies", lambda: largest)
    monkeypatch.setattr(alpaca_paper, "last_completed_session", lambda *_: world["etf"].index[-1])
    return world


@pytest.mark.parametrize("mode", ["combined", "etf"])
def test_orders_earn_what_the_backtest_earns(market: dict[str, pd.DataFrame], mode: str) -> None:
    """Weights computed with data up to a day must give the backtest's return of the next day, minus trading costs."""
    full = ml_alpha.run_v4().returns["V4_Combined_60_40" if mode == "combined" else "V4_ETF_Engine"]
    prices = pd.concat([market["etf"], market["stocks"]], axis=1)
    whole = {k: market[k] for k in ("etf", "stocks", "macro")}
    month_end, mid_month = pd.Timestamp("2026-09-30"), pd.Timestamp("2026-10-14")
    for day in (month_end, mid_month):
        market.update({k: df.loc[:day] for k, df in whole.items()})
        as_of, weights = alpaca_paper.compute_v4_target_weights(mode)
        assert as_of == str(day.date()) and not market["outside"] & set(weights)
        assert np.isclose(sum(weights.values()), 1.0)
        following = prices.index[prices.index.get_loc(day) + 1]
        change = prices.loc[following] / prices.loc[day] - 1.0
        cost = sum(w * change[t] for t, w in weights.items()) - full[following]
        assert 0 < cost < 0.002 if day == month_end else abs(cost) < 1e-6


def test_orders_need_current_prices_and_vix(market: dict[str, pd.DataFrame], monkeypatch: pytest.MonkeyPatch) -> None:
    vix = market["macro"]
    market["macro"] = vix.iloc[:-10]
    with pytest.raises(RuntimeError, match="VIX"):
        alpaca_paper.compute_v4_target_weights("etf")
    market["macro"] = vix
    monkeypatch.setattr(alpaca_paper, "last_completed_session", lambda *_: pd.Timestamp("2026-12-30"))
    with pytest.raises(RuntimeError, match="Prices end on 2026-12-24"):
        alpaca_paper.compute_v4_target_weights("etf")


def test_stock_and_etf_prices_must_end_on_the_same_day(market: dict[str, pd.DataFrame]) -> None:
    market["stocks"] = market["stocks"].iloc[:-1]
    with pytest.raises(RuntimeError, match="refresh the market data"):
        ml_alpha.run_v4()


def test_old_prices_are_downloaded_again_before_ordering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db, refreshed = tmp_path / "q.duckdb", []
    monkeypatch.setattr(bootstrap, "last_completed_session", lambda: pd.Timestamp("2026-12-24"))
    monkeypatch.setattr(bootstrap, "ensure_market_data", lambda _db, refresh: refreshed.append(refresh))
    for last in ("2026-12-23", "2026-12-24"):
        with duckdb.connect(str(db)) as con:
            con.execute(f"CREATE OR REPLACE TABLE market_prices_daily AS SELECT DATE '{last}' AS trade_date")
        bootstrap.ensure_order_inputs("etf", db)
    assert refreshed == [True, False]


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
