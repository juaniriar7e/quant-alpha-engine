"""The unattended daily run: it trades only when needed, never twice, and records how the account does."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant_engine import alpaca_paper, auto_paper

DAYS = pd.bdate_range("2026-12-01", periods=6)
TARGETS = {"SPY": 0.6, "BRK-B": 0.4}


class Broker:
    """A paper account that fills every order at once, except the rejected symbols. `move` is the change of all prices
    since the last close ($100)."""

    def __init__(self) -> None:
        self.cash, self.shares, self.last_equity, self.move = 100_000.0, {}, 100_000.0, 0.0
        self.is_open, self.rejected, self.sent = True, set(), []

    def value(self, symbol: str) -> float:
        return self.shares.get(symbol, 0.0) * self.price

    @property
    def price(self) -> float:
        return 100.0 * (1.0 + self.move)

    def request(self, method: str, path: str, base_url: str = "", body: dict | None = None) -> object:
        if method == "POST":
            symbol, sign = body["symbol"], 1 if body["side"] == "buy" else -1
            shares = float(body["qty"]) if "qty" in body else body["notional"] / self.price
            if symbol in self.rejected or (sign < 0 and shares > self.shares.get(symbol, 0.0)):
                raise OSError("rejected")
            self.cash -= sign * shares * self.price
            self.shares[symbol] = self.shares.get(symbol, 0.0) + sign * shares
            self.sent.append((body["side"], body["symbol"]))
            return {"id": str(len(self.sent))}
        if path == "/v2/clock":
            return {"is_open": self.is_open}
        if path == "/v2/account":
            return {"equity": self.cash + sum(map(self.value, self.shares)), "last_equity": self.last_equity}
        if path == "/v2/positions":
            return [
                {"symbol": s, "market_value": str(self.value(s)), "qty": repr(n), "lastday_price": "100"}
                for s, n in self.shares.items()
                if n > 0
            ]
        assert path.startswith("/v2/orders?status=open")
        return []


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    returns = pd.DataFrame({"V7": 0.01, "SPY_BuyHold": 0.02}, index=DAYS)
    w = SimpleNamespace(broker=Broker(), day=DAYS[0], targets=dict(TARGETS), portfolios=0, signals=[])

    def run_v7() -> SimpleNamespace:
        return SimpleNamespace(as_of=w.day, target_weights=w.targets, returns=returns.loc[: w.day])

    def wrote(_run: object) -> None:
        w.portfolios += 1

    monkeypatch.setattr(auto_paper, "run_v7", run_v7)
    monkeypatch.setattr(auto_paper, "write_portfolio", wrote)
    monkeypatch.setattr(auto_paper, "ensure_order_inputs", lambda: None)
    monkeypatch.setattr(auto_paper, "record_signal", lambda _run: w.signals.append(len(w.broker.sent)))
    monkeypatch.setattr(alpaca_paper, "load_macro_wide", lambda: pd.DataFrame({"VIXCLS": 15.0}, index=DAYS))
    monkeypatch.setattr(alpaca_paper, "attach_reference_prices", lambda orders, _as_of: orders)
    for module in (auto_paper, alpaca_paper):
        monkeypatch.setattr(module, "last_completed_session", lambda *_: w.day)
        monkeypatch.setattr(module, "_alpaca_request", w.broker.request)
    return w


def test_deviation_counts_cash() -> None:
    assert alpaca_paper.deviation(TARGETS, {}) == 1.0
    assert alpaca_paper.deviation(TARGETS, TARGETS) == 0.0
    assert np.isclose(alpaca_paper.deviation(TARGETS, {"SPY": 0.5, "BRK-B": 0.4}), 0.1)  # 10% in cash
    assert np.isclose(alpaca_paper.deviation(TARGETS, {"SPY": 0.4, "XLP": 0.6}), 0.6)


def test_it_only_trades_when_the_portfolio_changes(world: SimpleNamespace, tmp_path: Path) -> None:
    log, broker = tmp_path / "log.csv", world.broker
    auto_paper.run_daily(execute=True, log_path=log)
    assert broker.sent == [("buy", "SPY"), ("buy", "BRK.B")] and world.signals == [0]  # recorded before the orders

    assert "already recorded" in auto_paper.run_daily(execute=True, log_path=log)["status"]  # the second run of the day
    world.day, world.targets, broker.last_equity = DAYS[1], {"SPY": 0.61, "BRK-B": 0.39}, 100_900.0
    assert auto_paper.run_daily(execute=True, log_path=log)["orders"] == []  # a difference of 1%
    world.day, world.targets, broker.last_equity = DAYS[2], {"XLP": 0.6, "BRK-B": 0.4}, 101_500.0
    auto_paper.run_daily(execute=True, log_path=log)
    assert broker.sent[2:] == [("sell", "SPY"), ("buy", "XLP")]

    rows = auto_paper.read_log(log)
    assert rows["date"].tolist() == list(DAYS[:3]) and rows["equity"].tolist() == [100_000.0, 100_900.0, 101_500.0]
    assert np.allclose(rows["v7_model"], [1.0, 1.01, 1.0201]) and np.allclose(rows["spy"], [1.0, 1.02, 1.0404])
    assert rows["orders"].tolist() == [2, 0, 2] and rows["failed"].sum() == 0 and world.portfolios == 3


def test_a_big_move_at_the_open_is_not_a_reason_to_trade(world: SimpleNamespace, tmp_path: Path) -> None:
    log, broker = tmp_path / "log.csv", world.broker
    world.targets = {"SPY": 0.5}  # half in cash, so a fall changes the weights
    auto_paper.run_daily(execute=True, log_path=log)
    world.day, broker.move = DAYS[1], -0.12
    result = auto_paper.run_daily(execute=True, log_path=log)
    assert result["deviation"] == 0.0 and result["orders"] == []


def test_a_whole_position_is_sold_by_its_shares(world: SimpleNamespace, tmp_path: Path) -> None:
    """The price falls between reading the account and selling: an amount in dollars would exceed what is held."""
    log, broker = tmp_path / "log.csv", world.broker
    auto_paper.run_daily(execute=True, log_path=log)
    world.day, world.targets = DAYS[1], {"XLP": 0.6, "BRK-B": 0.4}
    answer = broker.request

    def falls_before_the_sale(method: str, path: str, base_url: str = "", body: dict | None = None) -> object:
        broker.move = -0.01 if method == "POST" else 0.0
        return answer(method, path, base_url, body)

    alpaca_paper._alpaca_request = falls_before_the_sale  # restored by the fixture
    result = auto_paper.run_daily(execute=True, log_path=log)
    assert result["failed"] == 0 and broker.shares["SPY"] == 0.0


def test_a_failed_order_is_tried_again_and_nothing_is_bought_twice(world: SimpleNamespace, tmp_path: Path) -> None:
    log = tmp_path / "log.csv"
    world.broker.rejected = {"BRK.B"}
    assert auto_paper.run_daily(execute=True, log_path=log)["failed"] == 1
    world.broker.rejected = set()
    assert auto_paper.run_daily(execute=True, log_path=log)["failed"] == 0
    assert world.broker.sent == [("buy", "SPY"), ("buy", "BRK.B")]
    row = auto_paper.read_log(log)
    assert len(row) == 1 and row["orders"].item() == 2 and row["failed"].item() == 0


def test_the_command_fails_when_an_order_fails(world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    monkeypatch.setattr("sys.argv", ["auto_paper", "--execute"])
    world.broker.rejected = {"SPY"}
    with pytest.raises(SystemExit, match="1 orders were not placed"):
        auto_paper.main()
    assert (tmp_path / "output" / "paper_v7.csv").exists()  # recorded anyway


def test_nothing_is_sent_or_written_in_a_preview_or_with_the_market_closed(world: SimpleNamespace, tmp_path: Path) -> None:
    log = tmp_path / "log.csv"
    preview = auto_paper.run_daily(log_path=log)
    assert [o["status"] for o in preview["orders"]] == ["DRY_RUN", "DRY_RUN"]
    world.broker.is_open = False
    assert "closed" in auto_paper.run_daily(execute=True, log_path=log)["status"]
    assert not world.broker.sent and not log.exists() and world.portfolios == 0 and not world.signals


def test_a_day_without_prices_yet_leaves_a_gap_that_is_filled_later(world: SimpleNamespace) -> None:
    returns = pd.DataFrame({"V7": 0.01, "SPY_BuyHold": 0.02}, index=DAYS)
    row = {"date": DAYS[0], "equity": 1.0, "deviation_pct": 0.0, "orders": 0, "failed": 0}
    log = auto_paper.update_log(auto_paper.read_log(Path("missing")), row, returns.iloc[:1])
    log = auto_paper.update_log(log, {**row, "date": DAYS[1]}, returns.iloc[:1])
    assert np.isnan(log["v7_model"].iloc[1])
    log = auto_paper.update_log(log, {**row, "date": DAYS[3]}, returns)  # the run of one day was missed
    assert np.allclose(log["v7_model"], [1.0, 1.01, 1.01**3], atol=1e-5)
