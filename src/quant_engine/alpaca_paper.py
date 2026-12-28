"""Alpaca Paper-Only Execution Client & Transaction Cost Analysis (TCA) Ledger.

Hard safety guards:
  - LIVE trading URLs are strictly blocked with RuntimeError.
  - No-short guard: SELL orders are never emitted for unheld symbols and are clamped to <= current_market_value.
  - Execution order: SELL orders first, then BUY orders.
  - Dry-run is the default; `--execute` is required to submit real paper orders.

Slippage: each submitted order carries the signal's close price in its `client_order_id`, so the
TCA sync compares the fill with the price the decision was based on, even if the local DB is lost.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from quant_engine.backtest import run_backtest
from quant_engine.market_calendar import SESSION, last_completed_session
from quant_engine.ml_alpha import V4Run, run_v4
from quant_engine.schemas import StrategyConfig
from quant_engine.storage import DEFAULT_DB_PATH, _connect, load_macro_wide, load_prices_wide, missing_tables

PAPER_BASE_URL = "https://paper-api.alpaca.markets"

_CLIENT_ID_RE = re.compile(r"^qae-(\d{8})-(\d+\.\d+)-[0-9a-f]+$")
_MAX_REFERENCE_AGE_DAYS = 7


class TcaSyncResult(NamedTuple):
    """Outcome of a TCA sync."""

    logged: int
    already_logged: int
    no_reference_price: int


class PaperAccount(NamedTuple):
    """The paper account, by ticker."""

    equity: float
    last_equity: float  # at the last close
    market_values: dict[str, float]
    quantities: dict[str, str]  # shares, exactly as Alpaca writes them
    last_weights: dict[str, float]  # share of the account at the prices of the last close


def _assert_paper_url(base_url: str) -> None:
    if base_url.rstrip("/") != PAPER_BASE_URL:
        raise RuntimeError("LIVE TRADING BLOCKED: paper-api.alpaca.markets only")


def _alpaca_headers() -> dict[str, str]:
    api_key = os.environ.get("APCA_API_KEY_ID")
    api_secret = os.environ.get("APCA_API_SECRET_KEY")
    if not api_key or not api_secret:
        raise RuntimeError("Missing APCA_API_KEY_ID / APCA_API_SECRET_KEY environment variables.")
    return {
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": api_secret,
        "Content-Type": "application/json",
    }


def _alpaca_symbol(ticker: str) -> str:
    """Share classes: BRK-B in our data (Yahoo style) is BRK.B at Alpaca."""
    return ticker.replace("-", ".")


def _app_symbol(symbol: str) -> str:
    return symbol.upper().replace(".", "-")


def _alpaca_request(method: str, path: str, base_url: str = PAPER_BASE_URL, body: dict[str, Any] | None = None) -> Any:
    _assert_paper_url(base_url)
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{PAPER_BASE_URL}{path}",
        data=data,
        headers=_alpaca_headers(),
        method=method,
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_alpaca_account_and_positions(base_url: str = PAPER_BASE_URL) -> PaperAccount:
    """Read the paper account and its positions."""
    _assert_paper_url(base_url)
    acct = _alpaca_request("GET", "/v2/account", base_url=base_url)
    equity = float(acct["equity"])
    last_equity = float(acct.get("last_equity") or equity)
    values: dict[str, float] = {}
    quantities: dict[str, str] = {}
    last_weights: dict[str, float] = {}
    for pos in _alpaca_request("GET", "/v2/positions", base_url=base_url):
        sym = _app_symbol(pos["symbol"])
        values[sym] = max(0.0, float(pos.get("market_value") or 0.0))
        at_last_close = values[sym]
        if pos.get("qty"):
            quantities[sym] = str(pos["qty"])
            if pos.get("lastday_price"):
                at_last_close = max(0.0, float(pos["qty"]) * float(pos["lastday_price"]))
        last_weights[sym] = at_last_close / last_equity if last_equity > 0 else 0.0
    return PaperAccount(equity, last_equity, values, quantities, last_weights)


def build_safe_rebalance_orders(
    target_weights: dict[str, float],
    equity_usd: float,
    current_market_values: dict[str, float],
    min_trade_usd: float = 10.0,
    quantities: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Compute strictly no-short rebalance orders ordered SELL-first, then BUY.

    A position that leaves the portfolio is sold by its number of shares, if known: an amount in dollars could exceed what
    is held when the price moves, and the sale would be rejected.
    """
    sells: list[dict[str, Any]] = []
    buys: list[dict[str, Any]] = []

    all_symbols = sorted(set(target_weights.keys()) | set(current_market_values.keys()))
    for sym in all_symbols:
        tgt_w = max(0.0, float(target_weights.get(sym, 0.0)))
        cur_mv = max(0.0, float(current_market_values.get(sym, 0.0)))
        tgt_mv = tgt_w * equity_usd
        delta = tgt_mv - cur_mv

        if abs(delta) < min_trade_usd:
            continue
        if delta < 0.0:
            # No-short safety guard: NEVER sell unheld symbol; clamp to <= current_market_value
            if cur_mv <= 0.0:
                continue
            sell_notional = min(abs(delta), cur_mv)
            if sell_notional >= min_trade_usd:
                sells.append(
                    {
                        "symbol": sym,
                        "side": "sell",
                        "type": "market",
                        "time_in_force": "day",
                        "notional": round(sell_notional, 2),
                        "target_weight": round(tgt_w, 4),
                        "current_value": round(cur_mv, 2),
                    }
                )
                if tgt_w == 0.0 and quantities and sym in quantities:
                    sells[-1]["qty"] = quantities[sym]
        else:
            buys.append(
                {
                    "symbol": sym,
                    "side": "buy",
                    "type": "market",
                    "time_in_force": "day",
                    "notional": round(delta, 2),
                    "target_weight": round(tgt_w, 4),
                    "current_value": round(cur_mv, 2),
                }
            )

    sells.sort(key=lambda o: o["notional"], reverse=True)
    buys.sort(key=lambda o: o["notional"], reverse=True)
    return sells + buys


def attach_reference_prices(
    orders: list[dict[str, Any]],
    as_of: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Add the signal's close price (`ref_price`) to each order; symbols without a recent close get None."""
    closes: dict[str, float] = {}
    tables = [t for t in ("equity_prices_daily", "market_prices_daily") if not missing_tables((t,), db_path)]
    con = _connect(db_path)
    try:
        for table in tables:
            rows = con.execute(
                f"""
                SELECT ticker, arg_max(adj_close, trade_date)
                FROM {table}
                WHERE trade_date BETWEEN CAST(? AS DATE) - {_MAX_REFERENCE_AGE_DAYS} AND CAST(? AS DATE)
                GROUP BY ticker
                """,
                [as_of, as_of],
            ).fetchall()
            closes.update({t: float(px) for t, px in rows})
    finally:
        con.close()
    return [{**o, "as_of": as_of, "ref_price": closes.get(o["symbol"])} for o in orders]


def _make_client_order_id(as_of: str, ref_price: float) -> str:
    return f"qae-{date.fromisoformat(as_of):%Y%m%d}-{ref_price:.4f}-{uuid.uuid4().hex[:12]}"


def _reference_price(client_order_id: str | None) -> float | None:
    match = _CLIENT_ID_RE.match(client_order_id or "")
    price = float(match.group(2)) if match else 0.0
    return price if price > 0 else None


def submit_paper_rebalance(
    orders_or_sheet: Any,
    base_url: str = PAPER_BASE_URL,
    dry_run: bool = True,
) -> list[dict[str, Any]]:
    """Submit or preview paper rebalance orders. Accepts either a list of order dicts or MonthlyOrderSheet.

    An order that fails is reported and the rest go on, except that nothing is bought after a failed sale: the account
    would end up with more than 100% invested.
    """
    _assert_paper_url(base_url)

    if hasattr(orders_or_sheet, "orders"):
        raw_orders = [
            {
                "symbol": o.ticker,
                "side": o.action.lower(),
                "type": "market",
                "time_in_force": "day",
                "notional": round(abs(o.delta_notional_usd), 2),
                "as_of": orders_or_sheet.as_of_date.isoformat(),
                "ref_price": o.last_close,
            }
            for o in orders_or_sheet.orders
            if o.action in ("BUY", "SELL") and abs(o.delta_notional_usd) >= 1.0
        ]
    else:
        raw_orders = list(orders_or_sheet)

    results: list[dict[str, Any]] = []
    sale_failed = False
    for o in raw_orders:
        payload = {
            "symbol": _alpaca_symbol(o["symbol"]),
            "side": o["side"],
            "type": o.get("type", "market"),
            "time_in_force": o.get("time_in_force", "day"),
        }
        if o.get("qty"):
            payload["qty"] = o["qty"]
        else:
            payload["notional"] = round(float(o["notional"]), 2)
        if o.get("ref_price") and o.get("as_of"):
            payload["client_order_id"] = _make_client_order_id(o["as_of"], o["ref_price"])
        if dry_run:
            results.append({"status": "DRY_RUN", **o})
        elif sale_failed and o["side"] == "buy":
            results.append({**o, "status": "SKIPPED", "reason": "a sale failed"})
        else:
            try:
                resp = _alpaca_request("POST", "/v2/orders", base_url=base_url, body=payload)
                results.append({"status": "SUBMITTED", "id": resp.get("id"), **o})
            except OSError as exc:  # includes HTTP errors and timeouts
                reason = exc.read().decode("utf-8", "replace")[:200] if isinstance(exc, urllib.error.HTTPError) else str(exc)
                results.append({**o, "status": "FAILED", "reason": reason})
                sale_failed = sale_failed or o["side"] == "sell"
    return results


def log_tca_fill(
    ticker: str,
    side: str,
    expected_price: float,
    fill_price: float,
    qty: float,
    db_path: Path = DEFAULT_DB_PATH,
    order_id: str | None = None,
    filled_at: datetime | None = None,
) -> float:
    """Compute signed slippage_bps and persist execution fill into DuckDB `paper_fills_tca`."""
    side_norm = side.upper()
    if side_norm not in ("BUY", "SELL"):
        raise ValueError(f"Invalid side: {side!r}. Expected 'BUY' or 'SELL'.")
    if expected_price <= 0:
        raise ValueError("expected_price must be positive.")

    raw_bps = ((fill_price - expected_price) / expected_price) * 10_000.0
    signed_slippage_bps = raw_bps if side_norm == "BUY" else -raw_bps

    con = _connect(db_path)
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_fills_tca (
                filled_at TIMESTAMPTZ,
                ticker VARCHAR,
                side VARCHAR,
                expected_price DOUBLE,
                fill_price DOUBLE,
                qty DOUBLE,
                slippage_bps DOUBLE
            )
            """
        )
        con.execute("ALTER TABLE paper_fills_tca ADD COLUMN IF NOT EXISTS order_id VARCHAR")
        con.execute(
            """
            INSERT INTO paper_fills_tca
                (filled_at, ticker, side, expected_price, fill_price, qty, slippage_bps, order_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                filled_at or datetime.now(timezone.utc),
                ticker,
                side_norm,
                expected_price,
                fill_price,
                qty,
                signed_slippage_bps,
                order_id,
            ],
        )
    finally:
        con.close()

    return round(signed_slippage_bps, 4)


def _logged_order_ids(db_path: Path) -> set[str]:
    if missing_tables(("paper_fills_tca",), db_path):
        return set()
    con = _connect(db_path)
    try:
        con.execute("ALTER TABLE paper_fills_tca ADD COLUMN IF NOT EXISTS order_id VARCHAR")
        rows = con.execute("SELECT order_id FROM paper_fills_tca WHERE order_id IS NOT NULL").fetchall()
        return {row[0] for row in rows}
    finally:
        con.close()


def sync_tca_from_alpaca(
    base_url: str = PAPER_BASE_URL,
    limit: int = 100,
    db_path: Path = DEFAULT_DB_PATH,
) -> TcaSyncResult:
    """Log new filled paper orders into DuckDB `paper_fills_tca`, once per order.

    Orders without a reference price (placed by hand or before it was recorded) are counted, not logged:
    their slippage is unknown, not zero.
    """
    orders = _alpaca_request("GET", f"/v2/orders?status=closed&limit={limit}", base_url=base_url)
    seen = _logged_order_ids(db_path)
    logged = already_logged = no_reference = 0
    for o in orders:
        if o.get("status") != "filled":
            continue
        fill_px = o.get("filled_avg_price")
        qty = o.get("filled_qty")
        if fill_px is None or qty is None or float(fill_px) <= 0 or float(qty) <= 0:
            continue
        order_id = str(o["id"])
        if order_id in seen:
            already_logged += 1
            continue
        expected = _reference_price(o.get("client_order_id"))
        if expected is None:
            no_reference += 1
            continue
        log_tca_fill(
            ticker=_app_symbol(o["symbol"]),
            side=str(o["side"]).upper(),
            expected_price=expected,
            fill_price=float(fill_px),
            qty=float(qty),
            db_path=db_path,
            order_id=order_id,
            filled_at=datetime.fromisoformat(o["filled_at"]) if o.get("filled_at") else None,
        )
        seen.add(order_id)
        logged += 1
    return TcaSyncResult(logged, already_logged, no_reference)


def _check_inputs(last_price: pd.Timestamp, macro_wide: pd.DataFrame, today: pd.Timestamp | None = None) -> None:
    """Refuse to size orders on old prices, or without the VIX that drives the brakes."""
    session = last_completed_session(today)
    if last_price < session - SESSION:  # one session of delay covers an unscheduled market closure
        raise RuntimeError(f"Prices end on {last_price.date()}, but the last session was {session.date()}; try again later.")
    vix = macro_wide["VIXCLS"].dropna() if "VIXCLS" in macro_wide.columns else pd.Series(dtype=float)
    if vix.empty or vix.index[-1] < last_price - pd.Timedelta(days=_MAX_REFERENCE_AGE_DAYS):
        raise RuntimeError("The VIX data is missing or old, so the risk brakes cannot be evaluated; try again later.")


def compute_v4_target_weights(mode: str = "combined", run: V4Run | None = None) -> tuple[str, dict[str, float]]:
    """The portfolio the V4 backtest holds now, for `--mode combined` (60/40) or `--mode etf`.

    It replays the backtest up to the last close, so every rule applies to the orders too: monthly signals only,
    rank buffer, no-trade band, VIX brake, circuit breaker and the IEF/SHY choice. `run` is a backtest already computed.
    """
    macro_wide = load_macro_wide()
    if mode == "etf":
        etf = run_backtest(load_prices_wide(), macro_wide, cfg=StrategyConfig())
        as_of, weights = etf.daily_returns.index[-1], etf.final_weights
    else:
        run = run or run_v4()
        as_of, weights = run.as_of, run.target_weights
    _check_inputs(as_of, macro_wide)
    weights = {t: w for t, w in weights.items() if w > 1e-4}
    total = sum(weights.values())
    return str(as_of.date()), {t: w / total for t, w in weights.items()}


def _check_no_open_orders(base_url: str) -> None:
    """Unfilled orders are not in the positions yet, so submitting again would duplicate them."""
    open_orders = _alpaca_request("GET", "/v2/orders?status=open&limit=500", base_url=base_url)
    if open_orders:
        symbols = ", ".join(sorted({_app_symbol(o["symbol"]) for o in open_orders}))
        raise RuntimeError(
            f"{len(open_orders)} orders are still open at Alpaca ({symbols}). Wait until they fill, or cancel them there."
        )


def deviation(targets: dict[str, float], held: dict[str, float]) -> float:
    """Share of the account that is not where the targets want it, counting cash: 0 = identical, 1 = nothing in common."""
    cash = sum(targets.values()) - sum(held.values())
    return (sum(abs(targets.get(t, 0.0) - held.get(t, 0.0)) for t in {*targets, *held}) + abs(cash)) / 2.0


def rebalance_paper_account(
    mode: str = "combined",
    execute: bool = False,
    base_url: str = PAPER_BASE_URL,
    run: V4Run | None = None,
    min_deviation: float = 0.0,
) -> dict[str, Any]:
    """Preview (default) or submit the orders that take the paper account to the V4 portfolio.

    No order is sent if the account differed from it by less than `min_deviation` at the last close. Today's prices are left
    out of that comparison: a big move at the open is not a change of portfolio.
    """
    if execute:
        _check_no_open_orders(base_url)
    account = fetch_alpaca_account_and_positions(base_url=base_url)
    as_of, targets = compute_v4_target_weights(mode=mode, run=run)
    gap = deviation(targets, account.last_weights)
    orders: list[dict[str, Any]] = []
    if gap >= min_deviation:
        orders = build_safe_rebalance_orders(targets, account.equity, account.market_values, quantities=account.quantities)
    orders = attach_reference_prices(orders, as_of)
    return {
        "as_of": as_of,
        "mode": mode,
        "execute": execute,
        "equity_usd": account.equity,
        "last_equity": account.last_equity,
        "held_positions": len(account.market_values),
        "deviation": gap,
        "orders": submit_paper_rebalance(orders, base_url=base_url, dry_run=not execute),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Alpaca Paper-Only Rebalance CLI")
    parser.add_argument("--mode", choices=["combined", "etf"], default="combined")
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--execute", action="store_true", default=False)
    parser.add_argument("--sync-tca", action="store_true", default=False)
    args = parser.parse_args()

    if args.sync_tca:
        res = sync_tca_from_alpaca()
        print(
            f"[TCA] Logged {res.logged} new fills to DuckDB `paper_fills_tca` "
            f"({res.already_logged} already logged, {res.no_reference_price} without a reference price)."
        )
        return

    out = rebalance_paper_account(mode=args.mode, execute=args.execute)
    results = out["orders"]

    mode_lbl = "EXECUTE (PAPER)" if args.execute else "DRY_RUN"
    print(f"=== ALPACA PAPER REBALANCE [{mode_lbl}] | mode={args.mode} | as_of={out['as_of']} | equity=${out['equity_usd']:,.2f} ===")
    print(f"Held positions: {out['held_positions']} | Planned orders: {len(results)}")
    print("| Side | Symbol | Target % | Current $ | Order Notional $ | Status |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['side'].upper()} | **{r['symbol']}** | {r.get('target_weight', 0)*100:.1f}% | "
            f"${r.get('current_value', 0):,.2f} | ${r['notional']:,.2f} | {r['status']} |"
        )


if __name__ == "__main__":
    main()
