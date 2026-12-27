"""Quant Alpha Engine V4 — Institutional Control Tower (Streamlit).

Zero emojis, zero custom CSS hacks, paper-only execution safeguards.
Launch with:
    uv run streamlit run src/quant_engine/dashboard.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import duckdb
import pandas as pd
import streamlit as st

from quant_engine.alpaca_paper import (
    PAPER_BASE_URL,
    build_safe_rebalance_orders,
    compute_v4_target_weights,
    fetch_alpaca_account_and_positions,
    submit_paper_rebalance,
    sync_tca_from_alpaca,
)
from quant_engine.storage import DEFAULT_DB_PATH

OUTPUT_DIR = Path("output")
LOCAL_ALPACA_ENV = Path.home() / ".config" / "alpaca" / "paper.env"


def _ensure_alpaca_env() -> bool:
    """Populate APCA_API_KEY_ID / APCA_API_SECRET_KEY silently without printing or logging values."""
    if os.getenv("APCA_API_KEY_ID") and os.getenv("APCA_API_SECRET_KEY"):
        return True

    # 1. Check Streamlit Cloud secrets
    try:
        key = st.secrets.get("APCA_API_KEY_ID")
        secret = st.secrets.get("APCA_API_SECRET_KEY")
        if key and secret:
            os.environ["APCA_API_KEY_ID"] = str(key)
            os.environ["APCA_API_SECRET_KEY"] = str(secret)
            return True
    except Exception:
        pass

    # 2. Check local paper.env
    if LOCAL_ALPACA_ENV.exists():
        for raw_line in LOCAL_ALPACA_ENV.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            v = v.strip().strip('"').strip("'")
            if k in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY") and v:
                os.environ[k] = v
        return bool(os.getenv("APCA_API_KEY_ID") and os.getenv("APCA_API_SECRET_KEY"))

    return False


def _query_duckdb_safe(sql: str, db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return con.execute(sql).df()
    except Exception:
        return pd.DataFrame()
    finally:
        con.close()


def _run_alpaca_rebalance(mode: str, execute: bool) -> dict[str, Any]:
    if not _ensure_alpaca_env():
        raise RuntimeError("Alpaca Paper credentials not configured (set env vars, st.secrets, or ~/.config/alpaca/paper.env).")
    equity_usd, _cur_w, cur_mv = fetch_alpaca_account_and_positions(base_url=PAPER_BASE_URL)
    as_of_str, target_w = compute_v4_target_weights(mode=mode)
    orders = build_safe_rebalance_orders(target_w, equity_usd, cur_mv)
    results = submit_paper_rebalance(orders, base_url=PAPER_BASE_URL, dry_run=not execute)
    return {
        "as_of": as_of_str,
        "mode": mode,
        "execute": execute,
        "equity_usd": equity_usd,
        "held_positions": len(cur_mv),
        "orders": results,
    }


def render_dashboard() -> None:
    st.set_page_config(page_title="Quant Alpha Engine V4 — Control Tower", layout="wide")
    st.title("Quant Alpha Engine V4 — Control Tower")
    st.caption("Zero-lookahead, strictly unlevered, paper-only control tower.")

    # Sidebar: Operations
    with st.sidebar:
        st.header("Operations")
        mode = st.selectbox("Strategy mode", options=["combined", "etf"], index=0)

        if st.button("Refresh Market & Macro Data", use_container_width=True):
            with st.spinner("Refreshing market and FRED macro data..."):
                try:
                    from quant_engine.data import ingest_all_market_data

                    ingest_all_market_data()
                    st.success("Market and macro data refreshed.")
                except Exception as exc:
                    st.error(f"Refresh failed: {exc}")

        if st.button("Run V4 Backtest", use_container_width=True):
            with st.spinner("Running V4 pipeline and ML comparison..."):
                try:
                    from quant_engine.ml_alpha import main as run_v4_ml_comparison
                    from quant_engine.pipeline import main as run_full_pipeline

                    run_full_pipeline()
                    run_v4_ml_comparison()
                    st.success("V4 backtest and tearsheet updated.")
                except Exception as exc:
                    st.error(f"Backtest failed: {exc}")

        st.divider()
        st.subheader("Alpaca Paper Execution")
        if st.button("Preview Paper Rebalance (Dry-Run)", use_container_width=True):
            with st.spinner("Computing dry-run rebalance against Alpaca Paper..."):
                try:
                    st.session_state["last_rebalance"] = _run_alpaca_rebalance(mode=mode, execute=False)
                    st.success("Dry-run preview ready.")
                except Exception as exc:
                    st.error(f"Preview failed: {exc}")

        confirm_exec = st.checkbox("Confirm Paper-Only Execution (paper-api.alpaca.markets)", value=False)
        if st.button("Execute Paper Rebalance", disabled=not confirm_exec, use_container_width=True):
            with st.spinner("Submitting paper orders to paper-api.alpaca.markets..."):
                try:
                    st.session_state["last_rebalance"] = _run_alpaca_rebalance(mode=mode, execute=True)
                    st.success("Paper rebalance submitted.")
                except Exception as exc:
                    st.error(f"Execution failed: {exc}")

        if st.button("Sync Alpaca TCA Fills", use_container_width=True):
            with st.spinner("Syncing closed paper fills..."):
                try:
                    if not _ensure_alpaca_env():
                        raise RuntimeError("Alpaca Paper credentials not configured.")
                    n = sync_tca_from_alpaca(base_url=PAPER_BASE_URL)
                    st.success(f"Synced {n} filled orders to paper_fills_tca.")
                except Exception as exc:
                    st.error(f"TCA sync failed: {exc}")

    # Live rebalance result banner (if present)
    if "last_rebalance" in st.session_state:
        rb = st.session_state["last_rebalance"]
        action_lbl = "SUBMITTED (PAPER)" if rb["execute"] else "DRY_RUN PREVIEW"
        with st.expander(f"Latest Alpaca Rebalance [{action_lbl}] — {rb['mode']} | as_of={rb['as_of']}", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Account Equity", f"${rb['equity_usd']:,.2f}")
            c2.metric("Held Positions", str(rb["held_positions"]))
            c3.metric("Planned Orders", str(len(rb["orders"])))
            if rb["orders"]:
                st.dataframe(pd.DataFrame(rb["orders"]), use_container_width=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Overview & Backtest V4",
            "Order Sheet & Signals",
            "Paper Ledger & TCA",
            "Stress Tests",
        ]
    )

    with tab1:
        tearsheet_path = OUTPUT_DIR / "v4_final_tearsheet.md"
        if tearsheet_path.exists():
            st.markdown(tearsheet_path.read_text())
        else:
            st.info("Run `uv run python -m quant_engine.ml_alpha` to generate `output/v4_final_tearsheet.md`.")

        col_a, col_b = st.columns(2)
        eq_img = OUTPUT_DIR / "v4_final_equity_curve.png"
        dd_img = OUTPUT_DIR / "tearsheet_equity_drawdown.png"
        with col_a:
            if eq_img.exists():
                st.image(str(eq_img), caption="V4 Final Equity Curves", use_container_width=True)
        with col_b:
            if dd_img.exists():
                st.image(str(dd_img), caption="ETF Engine Equity & Drawdown", use_container_width=True)

    with tab2:
        sheet_json = OUTPUT_DIR / "monthly_order_sheet.json"
        if sheet_json.exists():
            data = json.loads(sheet_json.read_text())
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("As Of", str(data.get("as_of_date", "N/A")))
            c2.metric("Regime", str(data.get("regime_label", "N/A")))
            vix_val = data.get("vix_level")
            c3.metric("VIX (FRED)", f"{vix_val:.2f}" if vix_val is not None else "N/A")
            yc_val = data.get("yield_curve_10y2y")
            c4.metric("10Y-2Y Spread", f"{yc_val:.2f}" if yc_val is not None else "N/A")

            orders = data.get("orders", [])
            if orders:
                df_orders = pd.DataFrame(orders)
                st.subheader("Target Allocation Weights")
                st.bar_chart(df_orders.set_index("ticker")["target_weight"])
                st.subheader("Order Breakdown")
                st.dataframe(df_orders, use_container_width=True)
        else:
            st.info("Run `uv run python -m quant_engine.pipeline` to generate `output/monthly_order_sheet.json`.")

        pb_os = OUTPUT_DIR / "phase_b_order_sheet.md"
        if pb_os.exists():
            with st.expander("Combined 60/40 Order Sheet (ETF V3 + Phase B Stocks)"):
                st.markdown(pb_os.read_text())

    with tab3:
        st.subheader("Paper Order Ledger (paper_order_ledger)")
        ledger_df = _query_duckdb_safe("SELECT * FROM paper_order_ledger ORDER BY logged_at DESC LIMIT 200")
        if ledger_df.empty:
            st.info("No rows in paper_order_ledger yet.")
        else:
            st.dataframe(ledger_df, use_container_width=True)

        st.subheader("Realized Execution TCA (paper_fills_tca)")
        tca_df = _query_duckdb_safe("SELECT * FROM paper_fills_tca ORDER BY filled_at DESC LIMIT 200")
        if tca_df.empty:
            st.info("No rows in paper_fills_tca yet.")
        else:
            st.metric("Average Slippage (bps)", f"{tca_df['slippage_bps'].mean():.2f}")
            st.dataframe(tca_df, use_container_width=True)

    with tab4:
        stress_path = OUTPUT_DIR / "stress_test_report.md"
        if stress_path.exists():
            st.markdown(stress_path.read_text())
        else:
            st.info("Run `uv run python -m quant_engine.stress_suite` to generate `output/stress_test_report.md`.")


if __name__ == "__main__":
    render_dashboard()
