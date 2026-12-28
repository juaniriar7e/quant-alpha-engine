"""Quant Alpha Engine V7 — Control Tower (Streamlit).

Zero emojis, zero custom CSS hacks, paper-only execution safeguards.
Launch with:
    uv run streamlit run src/quant_engine/dashboard.py
"""

from __future__ import annotations

import hmac
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


def _drop_outdated_modules() -> None:
    """Forget loaded `quant_engine` modules when their files changed.

    Streamlit Cloud updates the files of a running app but keeps old modules in memory, so a new dashboard could
    import names that the old modules do not have (ImportError until someone reboots the app).
    """
    newest = max(p.stat().st_mtime_ns for p in Path(_SRC_DIR, "quant_engine").glob("*.py"))
    if getattr(sys, "_quant_engine_version", None) != newest:
        for name in [n for n in sys.modules if n.split(".")[0] == "quant_engine"]:
            del sys.modules[name]
        sys._quant_engine_version = newest


_drop_outdated_modules()

import altair as alt
import duckdb
import pandas as pd
import streamlit as st

from quant_engine.alpaca_paper import (
    PAPER_BASE_URL,
    rebalance_paper_account,
    sync_tca_from_alpaca,
)
from quant_engine.auto_paper import LOG_PATH as AUTO_LOG_PATH, read_log
from quant_engine.bootstrap import ensure_order_inputs, ensure_v7_inputs
from quant_engine.edgar_client import FUNDAMENTALS_BASIS_LINE
from quant_engine.index_update import ensure_index_members
from quant_engine.market_calendar import SESSION, last_completed_session
from quant_engine.sp500_history import load_members, snapshot_is_old
from quant_engine.storage import DEFAULT_DB_PATH

OUTPUT_DIR = Path("output")
LOCAL_ALPACA_ENV = Path.home() / ".config" / "alpaca" / "paper.env"


def _render_index_status(report: Path, stocks: Path) -> None:
    """Check once a day whether the index changed, and whether the results shown are still current."""
    with st.spinner("Checking for a newer list of index members..."):
        error = ensure_index_members()
    latest = load_members(current=False)["snapshot_date"].max().date()
    members = load_members()
    today = members["snapshot_date"].max()
    if snapshot_is_old():
        st.warning(
            f"The list of index members is from {latest} and could not be updated"
            f"{f' ({error})' if error else ''}, so recent index changes are missing."
        )
    else:
        st.caption(f"Index members as of {today.date()} (quarterly history up to {latest}). The app checks for changes once a day.")
    if report.exists() and f"history up to `{latest}`" not in report.read_text():
        st.info("These results use an older list of index members. Press Refresh V7 to update them.")
    elif stocks.exists():
        left = sorted(set(pd.read_csv(stocks)["Ticker"]) - set(members.loc[members["snapshot_date"] == today, "ticker"]))
        if left:
            st.caption(f"No longer in the index: {', '.join(left)}. The next monthly signal replaces them.")


def _render_overview() -> None:
    report, stocks, growth = (OUTPUT_DIR / f for f in ("v7_tearsheet.md", "v7_stocks.csv", "v7_growth.csv"))
    _render_index_status(report, stocks)
    if not (report.exists() and growth.exists()):
        st.info("No V7 results yet. Press Refresh V7.")
        return
    _render_report(report)
    st.subheader("Growth of $1")
    curves = pd.read_csv(growth, parse_dates=["month"]).melt("month", var_name="Portfolio", value_name="value")
    chart = alt.Chart(curves).mark_line().encode(
        x=alt.X("month:T", title=None, axis=alt.Axis(format="%Y", tickCount="year")),
        y=alt.Y("value:Q", title="USD"),
        color=alt.Color("Portfolio:N", legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Portfolio", alt.Tooltip("month:T", format="%b %Y"), alt.Tooltip("value:Q", format=".2f")],
    )
    st.altair_chart(chart, use_container_width=True)
    engine_chart = OUTPUT_DIR / "tearsheet_equity_drawdown.png"
    if engine_chart.exists():
        st.image(str(engine_chart), caption="ETF Engine (60% of V7) since 2011", use_container_width=True)


def _render_portfolio(path: Path, stocks: Path) -> None:
    st.subheader("V7 Portfolio (what the paper orders aim for)")
    if not path.exists():
        st.info("No V7 portfolio yet. Press Refresh V7.")
        return
    data = json.loads(path.read_text())
    st.caption(
        f"Held by the backtest after the close of {data['as_of']}. Last monthly signal: {data['last_signal']}. "
        "Between signals the weights only drift with prices, unless the risk circuit breaker acts."
    )
    weights = pd.DataFrame(data["weights"])
    engine, book = st.columns(2)
    engine.metric("ETF Engine", f"{weights['ETF_Engine_pct'].sum():.1f}%")
    book.metric("Stock Book", f"{weights['Stock_Book_pct'].sum():.1f}%")
    st.dataframe(weights, use_container_width=True, hide_index=True)
    if stocks.exists():
        st.subheader("Why These Stocks")
        st.caption("Scores of the 50 stocks on the day of the last monthly signal.")
        st.dataframe(pd.read_csv(stocks), use_container_width=True, hide_index=True)


def _render_auto_paper(path: Path) -> None:
    st.subheader("Automatic Paper Trading")
    log = read_log(path)
    if log.empty:
        st.info(
            "No run recorded yet. GitHub Actions trades by itself on every market day, as long as the repository secrets "
            "APCA_API_KEY_ID and APCA_API_SECRET_KEY exist (Settings > Secrets and variables > Actions)."
        )
        return
    first, last = log.iloc[0], log.iloc[-1]
    account = log["equity"] / first["equity"]
    st.caption(f"Since the close of {first['date'].date()}, up to the close of {last['date'].date()}. GitHub Actions runs it every market day.")
    if last["date"] < last_completed_session() - 3 * SESSION:
        st.warning("No run has been recorded for more than three market days. Check the Actions tab in GitHub.")
    if last["failed"]:
        st.warning(f"{int(last['failed'])} orders were not placed in the last run. The next one tries again.")
    columns = st.columns(4)
    columns[0].metric("Account Equity", f"${last['equity']:,.2f}")
    for column, name, growth in zip(columns[1:], ("Account", "V7 Backtest", "SPY"), (account, log["v7_model"], log["spy"]), strict=True):
        known = growth.dropna()
        column.metric(f"{name} Return", f"{known.iloc[-1] - 1:+.2%}" if len(known) else "N/A")
    if len(log) > 1:
        curves = pd.DataFrame({"date": log["date"], "Account": account, "V7 Backtest": log["v7_model"], "SPY": log["spy"]})
        chart = alt.Chart(curves.melt("date", var_name="Portfolio", value_name="value").dropna()).mark_line().encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("value:Q", title="Growth of $1", scale=alt.Scale(zero=False)),
            color=alt.Color("Portfolio:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Portfolio", alt.Tooltip("date:T", format="%d %b %Y"), alt.Tooltip("value:Q", format=".4f")],
        )
        st.altair_chart(chart, use_container_width=True)
    table = log.assign(date=log["date"].dt.date).sort_values("date", ascending=False)
    st.dataframe(table, use_container_width=True, hide_index=True)


def _secret(name: str) -> str | None:
    """Read a Streamlit secret; None when it, or the secrets file, does not exist."""
    try:
        value = st.secrets.get(name)
    except Exception:
        return None
    return str(value) if value else None


def _alpaca_unlocked() -> bool:
    """Gate Alpaca actions behind DASHBOARD_PASSWORD on deployed apps, where anyone may have the URL.

    Keys stored in Streamlit secrets mean the app is deployed, so without a password it stays locked.
    Local runs (keys from the environment or paper.env) need no password unless one is set.
    """
    password = _secret("DASHBOARD_PASSWORD") or os.getenv("DASHBOARD_PASSWORD")
    if not password:
        if _secret("APCA_API_KEY_ID") is None:
            return True
        st.warning("Locked: add DASHBOARD_PASSWORD to the app secrets to enable Alpaca actions.")
        return False
    if st.session_state.get("operator_unlocked"):
        return True
    typed = st.text_input("Operator password", type="password")
    if typed:
        if hmac.compare_digest(typed.encode(), password.encode()):
            st.session_state["operator_unlocked"] = True
            return True
        st.error("Wrong password.")
    return False


def _render_report(path: Path) -> None:
    """Render a generated report, flagging SEC-based results computed before the TTM fix."""
    text = path.read_text()
    if FUNDAMENTALS_BASIS_LINE not in text:
        st.warning(
            "Outdated results: this report was generated before SEC income figures were converted to trailing "
            "twelve months, so its stock rankings and returns are unreliable. Re-run it to update."
        )
    # Relative image links only resolve on GitHub; the charts are shown separately with st.image.
    st.markdown(re.sub(r"^!\[.*?\]\(.*?\)$", "", text, flags=re.MULTILINE))


def _ensure_alpaca_env() -> bool:
    """Populate APCA_API_KEY_ID / APCA_API_SECRET_KEY silently without printing or logging values."""
    if os.getenv("APCA_API_KEY_ID") and os.getenv("APCA_API_SECRET_KEY"):
        return True

    # 1. Check Streamlit Cloud secrets
    key, secret = _secret("APCA_API_KEY_ID"), _secret("APCA_API_SECRET_KEY")
    if key and secret:
        os.environ["APCA_API_KEY_ID"] = key
        os.environ["APCA_API_SECRET_KEY"] = secret
        return True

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
    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            return con.execute(sql).df()
    except duckdb.Error:  # table not created yet, or the DB is being written by a refresh
        return pd.DataFrame()


def _run_alpaca_rebalance(execute: bool) -> dict[str, Any]:
    if not _ensure_alpaca_env():
        raise RuntimeError("Alpaca Paper credentials not configured (set env vars, st.secrets, or ~/.config/alpaca/paper.env).")
    ensure_order_inputs()
    return rebalance_paper_account(execute=execute)


def render_dashboard() -> None:
    st.set_page_config(page_title="Quant Alpha Engine V7 — Control Tower", layout="wide")
    st.title("Quant Alpha Engine V7 — Control Tower")
    st.caption("Zero-lookahead, strictly unlevered, paper-only control tower.")

    # Sidebar: Operations
    with st.sidebar:
        st.header("Operations")
        if st.button("Refresh V7", use_container_width=True):
            with st.spinner("Updating prices, macro and SEC data, then running V7. The first time takes several minutes..."):
                try:
                    from quant_engine.pipeline import main as run_etf_engine_report
                    from quant_engine.v7 import main as run_v7_report

                    ensure_v7_inputs()
                    run_etf_engine_report()
                    run_v7_report()
                    st.success("V7 updated.")
                except Exception as exc:
                    st.error(f"V7 refresh failed: {exc}")

        st.divider()
        st.subheader("Alpaca Paper Execution")
        unlocked = _alpaca_unlocked()  # locked actions are not rendered at all, so they cannot be triggered
        if unlocked and st.button("Preview Paper Rebalance (Dry-Run)", use_container_width=True):
            with st.spinner("Computing dry-run rebalance against Alpaca Paper..."):
                try:
                    st.session_state["last_rebalance"] = _run_alpaca_rebalance(execute=False)
                    st.success("Dry-run preview ready.")
                except Exception as exc:
                    st.error(f"Preview failed: {exc}")

        confirm_exec = unlocked and st.checkbox(
            "Confirm Paper-Only Execution (paper-api.alpaca.markets)", value=False
        )
        if unlocked and st.button("Execute Paper Rebalance", disabled=not confirm_exec, use_container_width=True):
            with st.spinner("Submitting paper orders to paper-api.alpaca.markets..."):
                try:
                    st.session_state["last_rebalance"] = _run_alpaca_rebalance(execute=True)
                    failed = [o for o in st.session_state["last_rebalance"]["orders"] if o["status"] != "SUBMITTED"]
                    if failed:
                        st.warning(f"{len(failed)} orders were not placed. The reasons are in the table.")
                    else:
                        st.success("Paper rebalance submitted.")
                except Exception as exc:
                    st.error(f"Execution failed: {exc}")

        if unlocked and st.button("Sync Alpaca TCA Fills", use_container_width=True):
            with st.spinner("Syncing closed paper fills..."):
                try:
                    if not _ensure_alpaca_env():
                        raise RuntimeError("Alpaca Paper credentials not configured.")
                    res = sync_tca_from_alpaca(base_url=PAPER_BASE_URL)
                    st.success(f"Logged {res.logged} new fills ({res.already_logged} already logged).")
                    if res.no_reference_price:
                        st.warning(
                            f"{res.no_reference_price} fills skipped: they have no recorded signal price, "
                            "so their slippage is unknown."
                        )
                except Exception as exc:
                    st.error(f"TCA sync failed: {exc}")

    # Live rebalance result banner (if present)
    if "last_rebalance" in st.session_state:
        rb = st.session_state["last_rebalance"]
        action_lbl = "SUBMITTED (PAPER)" if rb["execute"] else "DRY_RUN PREVIEW"
        with st.expander(f"Latest Alpaca Rebalance [{action_lbl}] — as_of={rb['as_of']}", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Account Equity", f"${rb['equity_usd']:,.2f}")
            c2.metric("Held Positions", str(rb["held_positions"]))
            c3.metric("Planned Orders", str(len(rb["orders"])))
            if rb["orders"]:
                st.dataframe(pd.DataFrame(rb["orders"]), use_container_width=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Overview", "Portfolio & Signals", "Paper Ledger & TCA", "Stress Tests", "Documentation & Guide"]
    )

    with tab1:
        _render_overview()

    with tab2:
        _render_portfolio(OUTPUT_DIR / "v7_portfolio.json", OUTPUT_DIR / "v7_stocks.csv")
        st.divider()
        st.subheader("ETF Engine Signal")
        st.caption("Weights inside the engine, which is 60% of V7, on an example of $10,000.")
        sheet_json = OUTPUT_DIR / "monthly_order_sheet.json"
        if sheet_json.exists():
            data = json.loads(sheet_json.read_text())
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Monthly Signal", str(data.get("signal_date", data.get("as_of_date", "N/A"))))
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
            st.info("No ETF signal yet. Press Refresh V7.")

    with tab3:
        _render_auto_paper(AUTO_LOG_PATH)
        st.divider()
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
            # Rows without order_id come from the old sync, which compared each fill with itself (always 0 bps).
            valid = tca_df[tca_df["order_id"].notna()] if "order_id" in tca_df.columns else tca_df.iloc[0:0]
            st.metric("Average Slippage (bps)", f"{valid['slippage_bps'].mean():.2f}" if len(valid) else "N/A")
            if len(valid) < len(tca_df):
                st.caption(f"Average excludes {len(tca_df) - len(valid)} old rows without a real reference price.")
            st.dataframe(tca_df, use_container_width=True)

    with tab4:
        stress_path = OUTPUT_DIR / "stress_test_report.md"
        if stress_path.exists():
            _render_report(stress_path)
        else:
            st.info("Run `uv run python -m quant_engine.stress_suite` to generate `output/stress_test_report.md`.")

    with tab5:
        st.markdown(
            """
## Guide: How to Interpret Charts & Operate the Engine

### V7 in Four Lines

* **60% ETF engine:** half in a fixed core (`SPY`, `QQQ`, `GLD`), half in the ETFs that have been rising with less risk. It moves to `IEF`/`SHY` when the market breaks.
* **40% stock book:** 50 S&P 500 stocks with equal weights, chosen every month for momentum and quality, at most 10 per sector.
* **Orders:** the paper account follows the portfolio of the backtest. It changes with the signal of each month end, or when the circuit breaker acts.
* **What to expect:** in the backtest it does not beat `SPY` or a plain 60/40 on Sharpe. It is a paper test, not a reason to move real money.

---

### 1. How to Read Each Chart

* **Equity Curve (Log Scale — Top Panel):**
  * Shows the growth of `$1` invested in the ETF engine from 2011 to today, net of `10 bps/side` transaction costs.
  * **Why log scale:** A `+10%` gain has the exact same visual height in 2012 as in 2026, allowing you to verify whether the edge persists in modern markets (`2023–2026`) rather than relying on one lucky decade.
  * **Decision rule:** Look for steady upward compounding with smaller shocks than `SPY`.

* **Underwater Drawdown (Middle Panel):**
  * Shows the percentage loss from the previous all-time high on every trading day (`0%` = all-time high; `-17%` = portfolio is 17% below its peak).
  * **Why it matters most:** Measures real psychological pain during crises (2020 COVID crash, 2022 rate-hike bear market).
  * **Decision rule:** Ask yourself if you can hold through the historical max drawdown without panic-selling. If `-17%` feels too high, lower `target_annual_vol` (e.g., from `14%` to `10%`).

* **Risk vs. Defensive Allocation (Bottom Panel):**
  * Shows the percentage of capital invested in risk ETFs/stocks vs. parked defensively in T-Bills (`SHY`) or Treasuries (`IEF`).
  * **Decision rule:** Defensive allocation should rise during systemic stress (`2020`, `2022`) and return to risk assets during calm bull regimes (`2023–2026`).

---

### 2. Key Performance Metrics

| Metric | Meaning |
| :--- | :--- |
| **CAGR** | Compound Annual Growth Rate net of transaction costs. |
| **Ann. Vol** | Annualized volatility (standard deviation of returns). Lower = smoother ride. |
| **Sharpe (vs SHY)** | Excess return over T-Bills per unit of total volatility. Above `0.80` unlevered over 15+ years is strong. |
| **Calmar** | `CAGR / |Max Drawdown|`. Measures reward per unit of worst-case crisis pain. |
| **Max Drawdown** | Worst peak-to-trough decline over the full period. |
| **Slippage (TCA, bps)** | Difference between the signal's close price, stored with each order, and the actual Alpaca fill price (`1 bp = 0.01%`). Keep average `< 15 bps`. |

---

### 3. Operating Workflow (Zero Terminal Needed)

On a deployed app the Alpaca actions stay hidden until you add `DASHBOARD_PASSWORD` to the app secrets and type it in the sidebar.

1. **Refresh V7 (Sidebar):** Downloads ETF and stock prices, the FRED macro series (`VIX`, `10Y-2Y` spread, `DFF`), today's index members and new SEC filings, then recomputes every V7 report. The first time covers about 500 companies and takes several minutes.
2. **Preview Paper Rebalance (Dry-Run):** Connects read-only to `paper-api.alpaca.markets`, reads your live Paper equity and current positions, and previews exact `BUY`/`SELL` orders (zero shorts allowed). The target is the portfolio the V7 backtest holds now, so it only changes with the month-end signal or the circuit breaker. If the prices are not from the last session, they are downloaded first.
3. **Execute Paper Rebalance:** Check `Confirm Paper-Only Execution` and click `Execute Paper Rebalance` to submit orders strictly to Alpaca Paper (live trading URLs are hard-blocked in code). It refuses while earlier orders are still open, so nothing is bought twice.
4. **Sync Alpaca TCA Fills:** After market orders fill, click `Sync Alpaca TCA Fills` to record actual fill prices and realized slippage in the **Paper Ledger & TCA** tab.

**Without pressing anything:** once the Alpaca paper keys are saved as repository secrets in GitHub, the `Paper trading` workflow does steps 2 and 3 by itself on every market day and records the account next to the backtest and SPY in the **Paper Ledger & TCA** tab. It only sends orders when at least 2% of the account differs from the V7 portfolio.

---

### 4. Regime & Discipline Rules

* **RISK_ON:** Healthy market (`VIX < 30`, broad uptrend). Capital deploys into top-ranked Momentum + Quality assets.
* **CAUTIOUS / STRESS_DEFENSIVE:** Trend gates breached or `VIX >= 30`. The engine automatically rotates capital into `SHY`/`IEF` — do not manually override the defensive brake.
* **Evaluation horizon:** Even strong systematic strategies experience negative months (~35% of the time). Evaluate live Paper Trading over **3–6+ months** before making any parameter changes or real-capital decisions.
            """
        )


if __name__ == "__main__":
    render_dashboard()
