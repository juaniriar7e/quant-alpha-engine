"""Unattended paper trading: run once per trading day (see `.github/workflows/paper-trading.yml`).

Each run compares the Alpaca paper account with the portfolio the V7 backtest holds after the last close. Both drift
with the same prices, so they only move apart when the backtest trades (monthly signal, circuit breaker) or when an order
failed. Orders are sent only then, which also makes a repeated or missed run harmless.

`output/paper_v7.csv` has one row per session, with the account's closing equity next to the growth of $1 in the
backtest and in SPY since the first row.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from quant_engine.alpaca_paper import _alpaca_request, rebalance_paper_account
from quant_engine.bootstrap import ensure_order_inputs
from quant_engine.market_calendar import last_completed_session
from quant_engine.v7 import V7Run, record_signal, run_v7, write_portfolio

LOG_PATH = Path("output/paper_v7.csv")
MIN_DEVIATION = 0.02  # share of the account out of place; smaller differences are not worth an order
_COLUMNS = ["date", "equity", "v7_model", "spy", "deviation_pct", "orders", "failed"]


def read_log(path: Path = LOG_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=_COLUMNS)
    return pd.read_csv(path, parse_dates=["date"])


def update_log(log: pd.DataFrame, row: dict, returns: pd.DataFrame) -> pd.DataFrame:
    """Add the session, or replace it if a run was repeated, and recompute both benchmarks from the first row on."""
    earlier = log[log["date"] == row["date"]]
    row = {**row, "orders": row["orders"] + int(earlier["orders"].sum())}
    rows = [*log[log["date"] != row["date"]].to_dict("records"), row]
    out = pd.DataFrame(rows, columns=_COLUMNS).sort_values("date", ignore_index=True)
    since = returns.loc[returns.index > out["date"].iloc[0]]
    for column, source in (("v7_model", "V7"), ("spy", "SPY_BuyHold")):
        growth = (1.0 + since[source]).cumprod()
        growth.loc[out["date"].iloc[0]] = 1.0
        out[column] = growth.reindex(out["date"]).round(5).to_numpy()
    return out


def run_daily(execute: bool = False, log_path: Path = LOG_PATH) -> dict:
    """Bring the paper account to the V7 portfolio if needed. Without `execute` nothing is sent or written."""
    if not _alpaca_request("GET", "/v2/clock")["is_open"]:
        return {"status": "The market is closed: nothing to do."}
    session = last_completed_session()
    log = read_log(log_path)
    if execute and ((log["date"] == session) & (log["failed"] == 0)).any():
        return {"status": f"The session of {session.date()} is already recorded: nothing to do."}

    ensure_order_inputs()
    run: V7Run = run_v7()
    if execute:
        record_signal(run)  # before any order, so a run that breaks halfway keeps the same choice
    result = rebalance_paper_account(execute=execute, run=run, min_deviation=MIN_DEVIATION)
    result["failed"] = sum(o["status"] in ("FAILED", "SKIPPED") for o in result["orders"])
    if execute:
        row = {
            "date": session,
            "equity": round(result["last_equity"], 2),
            "deviation_pct": round(result["deviation"] * 100, 2),
            "orders": len(result["orders"]) - result["failed"],
            "failed": result["failed"],
        }
        update_log(log, row, run.returns).to_csv(log_path, index=False, date_format="%Y-%m-%d")
        write_portfolio(run)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily unattended run on the Alpaca paper account")
    parser.add_argument("--execute", action="store_true", help="send the orders and record the day (default: preview)")
    args = parser.parse_args()

    result = run_daily(execute=args.execute)
    if "status" in result:
        print(result["status"])
        return
    print(f"Prices up to {result['as_of']}. {result['deviation']:.1%} of the account differs from the V7 portfolio.")
    if not result["orders"]:
        print(f"Below {MIN_DEVIATION:.0%}: no orders needed.")
        return
    print("\n| Side | Symbol | Amount | Status | Reason |\n| --- | --- | ---: | --- | --- |")
    for o in result["orders"]:
        print(f"| {o['side']} | {o['symbol']} | ${o['notional']:,.2f} | {o['status']} | {o.get('reason', '')} |")
    if result["failed"]:
        raise SystemExit(f"{result['failed']} orders were not placed. The next run will try again.")


if __name__ == "__main__":
    main()
