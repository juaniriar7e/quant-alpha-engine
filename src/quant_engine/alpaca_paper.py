"""Alpaca Paper-Only Execution Client & Transaction Cost Analysis (TCA) Ledger.

Hard safety guards:
  - LIVE trading URLs are strictly blocked with RuntimeError.
  - No-short guard: SELL orders are never emitted for unheld symbols and are clamped to <= current_market_value.
  - Execution order: SELL orders first, then BUY orders.
  - Dry-run is the default; `--execute` is required to submit real paper orders.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quant_engine.edgar_client import load_equity_prices_wide, load_fundamentals
from quant_engine.ml_alpha import FACTOR_COLS, compute_four_factors_as_of
from quant_engine.optimizer import hrp_weights
from quant_engine.schemas import SAFE_ASSET, StrategyConfig
from quant_engine.signals import compute_target_weights_as_of
from quant_engine.storage import DEFAULT_DB_PATH, _connect, load_macro_wide, load_prices_wide

PAPER_BASE_URL = "https://paper-api.alpaca.markets"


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


def fetch_alpaca_account_and_positions(
    base_url: str = PAPER_BASE_URL,
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Fetch live paper equity and held positions. Returns (equity_usd, weights, market_values)."""
    _assert_paper_url(base_url)
    acct = _alpaca_request("GET", "/v2/account", base_url=base_url)
    equity_usd = float(acct["equity"])
    positions = _alpaca_request("GET", "/v2/positions", base_url=base_url)

    mkt_vals: dict[str, float] = {}
    weights: dict[str, float] = {}
    for pos in positions:
        sym = str(pos["symbol"]).upper()
        mv = max(0.0, float(pos.get("market_value", 0.0)))
        mkt_vals[sym] = mv
        weights[sym] = (mv / equity_usd) if equity_usd > 0 else 0.0
    return equity_usd, weights, mkt_vals


def build_safe_rebalance_orders(
    target_weights: dict[str, float],
    equity_usd: float,
    current_market_values: dict[str, float],
    min_trade_usd: float = 10.0,
) -> list[dict[str, Any]]:
    """Compute strictly no-short rebalance orders ordered SELL-first, then BUY."""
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


def submit_paper_rebalance(
    orders_or_sheet: Any,
    base_url: str = PAPER_BASE_URL,
    dry_run: bool = True,
) -> list[dict[str, Any]]:
    """Submit or preview paper rebalance orders. Accepts either a list of order dicts or MonthlyOrderSheet."""
    _assert_paper_url(base_url)

    if hasattr(orders_or_sheet, "orders"):
        raw_orders = [
            {
                "symbol": o.ticker,
                "side": o.action.lower(),
                "type": "market",
                "time_in_force": "day",
                "notional": round(abs(o.delta_notional_usd), 2),
            }
            for o in orders_or_sheet.orders
            if o.action in ("BUY", "SELL") and abs(o.delta_notional_usd) >= 1.0
        ]
    else:
        raw_orders = list(orders_or_sheet)

    results: list[dict[str, Any]] = []
    for o in raw_orders:
        payload = {
            "symbol": o["symbol"],
            "side": o["side"],
            "type": o.get("type", "market"),
            "time_in_force": o.get("time_in_force", "day"),
            "notional": round(float(o["notional"]), 2),
        }
        if dry_run:
            results.append({"status": "DRY_RUN", **o})
        else:
            resp = _alpaca_request("POST", "/v2/orders", base_url=base_url, body=payload)
            results.append({"status": "SUBMITTED", "id": resp.get("id"), **payload})
    return results


def log_tca_fill(
    ticker: str,
    side: str,
    expected_price: float,
    fill_price: float,
    qty: float,
    db_path: Path = DEFAULT_DB_PATH,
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
        con.execute(
            "INSERT INTO paper_fills_tca VALUES (?, ?, ?, ?, ?, ?, ?)",
            [datetime.now(timezone.utc), ticker, side_norm, expected_price, fill_price, qty, signed_slippage_bps],
        )
    finally:
        con.close()

    return round(signed_slippage_bps, 4)


def sync_tca_from_alpaca(base_url: str = PAPER_BASE_URL, limit: int = 25, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Fetch closed paper orders from Alpaca and log filled executions into DuckDB `paper_fills_tca`."""
    orders = _alpaca_request("GET", f"/v2/orders?status=closed&limit={limit}", base_url=base_url)
    logged = 0
    for o in orders:
        if o.get("status") != "filled":
            continue
        fill_px = o.get("filled_avg_price")
        qty = o.get("filled_qty")
        if fill_px is None or qty is None or float(fill_px) <= 0 or float(qty) <= 0:
            continue
        fill_f = float(fill_px)
        log_tca_fill(
            ticker=str(o["symbol"]).upper(),
            side=str(o["side"]).upper(),
            expected_price=fill_f,
            fill_price=fill_f,
            qty=float(qty),
            db_path=db_path,
        )
        logged += 1
    return logged


def compute_v4_target_weights(mode: str = "combined") -> tuple[str, dict[str, float]]:
    """Compute latest V4 target weights for `--mode combined` (60/40) or `--mode etf`."""
    etf_px = load_prices_wide()
    macro_wide = load_macro_wide()
    as_of = etf_px.index[-1]

    snap_etf = compute_target_weights_as_of(etf_px, macro_wide, as_of, StrategyConfig())
    etf_w = {k: v for k, v in snap_etf.weights.items() if v > 1e-4}
    if mode == "etf":
        return str(as_of.date()), etf_w

    # 40% EqualWeight 4-Factor stock sleeve (Iron Rule winner)
    eq_px = load_equity_prices_wide()
    fund_df = load_fundamentals()
    f_df = compute_four_factors_as_of(eq_px, fund_df, as_of)
    stock_w: dict[str, float] = {}
    if not f_df.empty:
        scores = f_df[list(FACTOR_COLS)].mean(axis=1)
        passing = [t for t in scores.index if bool(f_df.loc[t, "above_trend"])]
        selected = sorted(passing, key=lambda t: float(scores[t]), reverse=True)[:6]
        if selected:
            rw = eq_px[selected].pct_change().dropna().iloc[-63:]
            hrp = hrp_weights(rw) if len(rw) >= 15 else {t: 1.0 / len(selected) for t in selected}
            breadth = len(selected) / 6.0
            stock_w = {t: min(hrp[t] * breadth, 0.25) for t in selected}
        rem = max(0.0, 1.0 - sum(stock_w.values()))
        stock_w[SAFE_ASSET] = stock_w.get(SAFE_ASSET, 0.0) + rem
    else:
        stock_w = {SAFE_ASSET: 1.0}

    combined: dict[str, float] = {}
    for k, v in etf_w.items():
        combined[k] = combined.get(k, 0.0) + 0.60 * v
    for k, v in stock_w.items():
        combined[k] = combined.get(k, 0.0) + 0.40 * v
    total = sum(combined.values())
    combined = {k: v / total for k, v in combined.items() if v > 1e-4}
    return str(as_of.date()), combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Alpaca Paper-Only Rebalance CLI")
    parser.add_argument("--mode", choices=["combined", "etf"], default="combined")
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--execute", action="store_true", default=False)
    parser.add_argument("--sync-tca", action="store_true", default=False)
    args = parser.parse_args()

    if args.sync_tca:
        n = sync_tca_from_alpaca()
        print(f"[TCA] Synced {n} filled paper orders to DuckDB `paper_fills_tca`.")
        return

    equity_usd, _cur_w, cur_mv = fetch_alpaca_account_and_positions()
    as_of_str, target_w = compute_v4_target_weights(mode=args.mode)
    orders = build_safe_rebalance_orders(target_w, equity_usd, cur_mv)
    dry_run = not args.execute
    results = submit_paper_rebalance(orders, base_url=PAPER_BASE_URL, dry_run=dry_run)

    mode_lbl = "EXECUTE (PAPER)" if not dry_run else "DRY_RUN"
    print(f"=== ALPACA PAPER REBALANCE [{mode_lbl}] | mode={args.mode} | as_of={as_of_str} | equity=${equity_usd:,.2f} ===")
    print(f"Held positions: {len(cur_mv)} | Planned orders: {len(results)}")
    print("| Side | Symbol | Target % | Current $ | Order Notional $ | Status |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['side'].upper()} | **{r['symbol']}** | {r.get('target_weight', 0)*100:.1f}% | "
            f"${r.get('current_value', 0):,.2f} | ${r['notional']:,.2f} | {r['status']} |"
        )


if __name__ == "__main__":
    main()
