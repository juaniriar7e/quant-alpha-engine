"""Phase B: Single-Stock Quality + Momentum Sleeve backed by Point-in-Time SEC EDGAR fundamentals.

Combines cross-sectional fundamental quality (operating margin, ROA, equity ratio) keyed strictly
by SEC `filed_date <= as_of_date` with risk-adjusted momentum, inverse-vol sizing, hysteresis,
regime-adaptive vol targeting, and dynamic IEF/SHY safe harbor.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant_engine.backtest import _month_end_trading_dates, compute_performance_metrics, run_backtest
from quant_engine.edgar_client import (
    FUNDAMENTALS_BASIS_LINE,
    load_equity_prices_wide,
)
from quant_engine.schemas import SAFE_ASSET, StrategyConfig
from quant_engine.sp500_history import load_largest_companies, load_v4_fundamentals, v4_universe_as_of
from quant_engine.storage import load_macro_wide, load_prices_wide

OUTPUT_DIR = Path("output")


# A ratio a company stopped reporting must become missing, not stay frozen at its last value.
MAX_FUNDAMENTALS_AGE_DAYS = 400


def get_latest_fundamentals_as_of(
    fund_df: pd.DataFrame,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """Return the most recent value of each ratio per ticker with `filed_date <= as_of_date` (zero look-ahead).

    Periods that ended more than `MAX_FUNDAMENTALS_AGE_DAYS` before `as_of_date` are ignored.
    """
    ts = pd.Timestamp(as_of_date)
    oldest = ts - pd.Timedelta(days=MAX_FUNDAMENTALS_AGE_DAYS)
    eligible = fund_df[(fund_df["filed_date"] <= ts) & (fund_df["period_end"] >= oldest)]
    if eligible.empty:
        return pd.DataFrame(
            columns=["ticker", "filed_date", "period_end", "form", "operating_margin", "roa", "equity_ratio"]
        )
    latest = (
        eligible.sort_values(["ticker", "filed_date", "period_end"])
        .groupby("ticker", as_index=False)
        .last()
    )
    return latest


def _zscore_winsorized(series: pd.Series, clip: float = 3.0) -> pd.Series:
    std = float(series.std(ddof=1))
    if not np.isfinite(std) or std == 0.0:
        return pd.Series(0.0, index=series.index)
    z = (series - float(series.mean())) / std
    return z.clip(-clip, clip)


def compute_phase_b_weights_as_of(
    eq_prices: pd.DataFrame,
    etf_prices: pd.DataFrame,
    fund_df: pd.DataFrame,
    macro_wide: pd.DataFrame | None,
    as_of_date: pd.Timestamp,
    universe: Sequence[str],
    top_k: int = 6,
    rank_buffer: int = 2,
    max_single_weight: float = 0.25,
    target_annual_vol: float = 0.16,
    vix_stress_threshold: float = 30.0,
    vix_stress_scale: float = 0.65,
    prev_holdings: set[str] | None = None,
) -> tuple[dict[str, float], str, list[str], dict[str, float]]:
    """Compute strictly point-in-time Phase B stock + safe harbor target weights."""
    ts = pd.Timestamp(as_of_date)
    px = eq_prices.loc[:ts]
    etf_px = etf_prices.loc[:ts]

    latest_fund = get_latest_fundamentals_as_of(fund_df, ts).set_index("ticker")
    daily_rets = px.pct_change().dropna(how="all")

    mom_scores: dict[str, float] = {}
    vols: dict[str, float] = {}
    above_trend: dict[str, bool] = {}

    for ticker in universe:
        if ticker not in px.columns:
            continue
        s = px[ticker].dropna()
        if len(s) < 253:
            continue
        r63 = float(s.iloc[-1] / s.iloc[-64] - 1.0)
        r126 = float(s.iloc[-1] / s.iloc[-127] - 1.0)
        r252_ex21 = float(s.iloc[-22] / s.iloc[-253] - 1.0)
        blended = 0.25 * r63 + 0.35 * r126 + 0.40 * r252_ex21

        rw = daily_rets[ticker].dropna().iloc[-63:]
        ann_vol = max(float(rw.std(ddof=1) * np.sqrt(252.0)) if len(rw) >= 20 else 0.25, 0.08)
        sma_200 = float(s.iloc[-200:].mean())

        mom_scores[ticker] = blended / ann_vol
        vols[ticker] = ann_vol
        above_trend[ticker] = float(s.iloc[-1]) > sma_200

    valid_tickers = [t for t in universe if t in mom_scores and t in latest_fund.index]
    if not valid_tickers:
        return {SAFE_ASSET: 1.0}, "CAUTIOUS", [], {}

    q_df = latest_fund.loc[valid_tickers, ["operating_margin", "roa", "equity_ratio"]].copy()
    q_z_cols = [
        _zscore_winsorized(q_df[c].fillna(q_df[c].median()))
        for c in ("operating_margin", "roa", "equity_ratio")
    ]
    quality_z = pd.concat(q_z_cols, axis=1).mean(axis=1)
    momentum_z = _zscore_winsorized(pd.Series({t: mom_scores[t] for t in valid_tickers}))
    composite = 0.50 * quality_z + 0.50 * momentum_z

    passing = [t for t in valid_tickers if above_trend.get(t, False)]
    ranked_passing = sorted(passing, key=lambda t: float(composite[t]), reverse=True)

    # Hysteresis rank buffer
    selected: list[str] = []
    if prev_holdings:
        cutoff = top_k + rank_buffer
        buf_list = ranked_passing[:cutoff]
        for t in buf_list:
            if t in prev_holdings and len(selected) < top_k:
                selected.append(t)
    for t in ranked_passing:
        if len(selected) >= top_k:
            break
        if t not in selected:
            selected.append(t)

    risk_weights: dict[str, float] = {}
    if selected:
        inv_vols = {t: 1.0 / vols[t] for t in selected}
        total_inv = sum(inv_vols.values())
        breadth = len(selected) / float(top_k)
        risk_weights = {t: min((inv_vols[t] / total_inv) * breadth, max_single_weight) for t in selected}

    # Regime-adaptive vol targeting
    is_cautious = len(selected) < top_k
    active_vol_target = min(target_annual_vol, 0.10) if is_cautious else target_annual_vol
    if selected:
        cov_w = daily_rets[selected].dropna().iloc[-63:]
        if len(cov_w) >= 20:
            cov_mat = cov_w.cov().to_numpy(dtype=float) * 252.0
            w_vec = np.array([risk_weights[t] for t in selected], dtype=float)
            est_vol = float(np.sqrt(max(float(w_vec @ cov_mat @ w_vec), 0.0)))
            if est_vol > active_vol_target and est_vol > 0:
                scale = min(1.0, active_vol_target / est_vol)
                risk_weights = {t: w * scale for t, w in risk_weights.items()}

    # VIX stress brake
    vix_level: float | None = None
    if macro_wide is not None and not macro_wide.empty:
        ms = macro_wide.loc[:ts]
        if not ms.empty and "VIXCLS" in ms.columns and ms["VIXCLS"].notna().any():
            vix_level = float(ms["VIXCLS"].dropna().iloc[-1])

    if vix_level is not None and vix_level >= vix_stress_threshold:
        regime = "STRESS_DEFENSIVE"
        risk_weights = {t: w * vix_stress_scale for t, w in risk_weights.items()}
    elif is_cautious:
        regime = "CAUTIOUS"
    else:
        regime = "RISK_ON"

    # Dynamic IEF/SHY safe harbor
    def_target = SAFE_ASSET
    if "IEF" in etf_px.columns and SAFE_ASSET in etf_px.columns:
        ief_s = etf_px["IEF"].dropna()
        shy_s = etf_px[SAFE_ASSET].dropna()
        if len(ief_s) >= 200 and len(shy_s) >= 64:
            if float(ief_s.iloc[-1]) > float(ief_s.iloc[-200:].mean()):
                if float(ief_s.iloc[-1] / ief_s.iloc[-64] - 1.0) > float(shy_s.iloc[-1] / shy_s.iloc[-64] - 1.0):
                    def_target = "IEF"

    full_w = dict(risk_weights)
    rem = max(0.0, 1.0 - sum(risk_weights.values()))
    if rem > 0:
        full_w[def_target] = full_w.get(def_target, 0.0) + rem

    scores_out = {t: round(float(composite[t]), 4) for t in selected}
    return full_w, regime, selected, scores_out


def run_phase_b_pipeline() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    etf_px = load_prices_wide()
    eq_px = load_equity_prices_wide()
    fund_df = load_v4_fundamentals()
    largest = load_largest_companies()
    macro_wide = load_macro_wide()

    # Phase A (ETF V3) backtest
    res_a = run_backtest(etf_px, macro_wide, cfg=StrategyConfig())

    # Align dates strictly with Phase A evaluation dates
    eval_dates = res_a.daily_returns.index
    all_tickers = list(eq_px.columns) + ["IEF", SAFE_ASSET]
    combined_px = pd.concat([eq_px, etf_px[["IEF", SAFE_ASSET]]], axis=1).reindex(etf_px.index).ffill()
    daily_rets = combined_px[all_tickers].pct_change().fillna(0.0)
    month_ends = _month_end_trading_dates(etf_px.index, complete_only=True)

    tx_rate = 10.0 / 10_000.0
    start_dt = eval_dates[0]
    w_dict, regime, selected, scores_out = compute_phase_b_weights_as_of(
        eq_px, etf_px, fund_df, macro_wide, start_dt, v4_universe_as_of(largest, start_dt)
    )
    current_w = np.array([w_dict.get(t, 0.0) for t in all_tickers], dtype=float)
    pending_w: np.ndarray | None = None
    prev_sel: set[str] = set(selected)
    last_w_dict, last_regime, last_selected, last_scores = w_dict, regime, selected, scores_out

    pb_rets: list[float] = []
    total_turnover = 0.0
    for dt in eval_dates:
        r_vec = daily_rets.loc[dt].to_numpy(dtype=float)
        tx_cost = 0.0
        if pending_w is not None:
            total_turnover += float(np.abs(pending_w - current_w).sum() / 2.0)
            tx_cost = float(np.abs(pending_w - current_w).sum()) * tx_rate
            current_w = pending_w.copy()
            pending_w = None

        net_r = float(np.dot(current_w, r_vec)) - tx_cost
        pb_rets.append(net_r)

        grown = current_w * (1.0 + r_vec)
        if grown.sum() > 0:
            current_w = grown / grown.sum()

        if dt in month_ends:
            w_dict, regime, selected, scores_out = compute_phase_b_weights_as_of(
                eq_px, etf_px, fund_df, macro_wide, dt, v4_universe_as_of(largest, dt), prev_holdings=prev_sel
            )
            pending_w = np.array([w_dict.get(t, 0.0) for t in all_tickers], dtype=float)
            prev_sel = set(selected)
            last_w_dict, last_regime, last_selected, last_scores = w_dict, regime, selected, scores_out

    ret_df = res_a.daily_returns.copy()
    ret_df["QualityMom_Stocks"] = pd.Series(pb_rets, index=eval_dates)
    ret_df["Combined_60_40"] = 0.60 * ret_df["AlphaEngine"] + 0.40 * ret_df["QualityMom_Stocks"]

    rf = ret_df["SHY_Cash"]
    metrics: dict[str, dict[str, float]] = {}
    for col in ("Combined_60_40", "QualityMom_Stocks", "AlphaEngine", "SPY_BuyHold", "Balanced_60_40"):
        metrics[col] = compute_performance_metrics(ret_df[col], rf_returns=rf)

    n_years = len(eval_dates) / 252.0
    pb_turnover = round(total_turnover / max(n_years, 1e-6), 2)

    print("=== PHASE B & COMBINED SUMMARY ===")
    for col in ("Combined_60_40", "QualityMom_Stocks", "AlphaEngine", "SPY_BuyHold", "Balanced_60_40"):
        m = metrics[col]
        print(
            f"{col:<18} | CAGR={m['cagr']*100:.2f}% | Vol={m['ann_vol']*100:.2f}% | "
            f"Sharpe={m['sharpe']:.2f} | Calmar={m['calmar']:.2f} | MaxDD={m['max_drawdown']*100:.2f}%"
        )
    print(f"Phase B Stock Turnover: {pb_turnover:.2f}x/yr | Latest Regime: {last_regime}")
    print(f"Top Stock Picks ({res_a.last_snapshot.as_of_date.date()}): {last_selected}")

    # Equity curve chart
    eq_curves = (1.0 + ret_df[["Combined_60_40", "QualityMom_Stocks", "AlphaEngine", "SPY_BuyHold", "Balanced_60_40"]]).cumprod()
    fig, ax = plt.subplots(figsize=(11, 6))
    for col, lbl in [
        ("Combined_60_40", "Combined (60% ETF V3 / 40% Stocks)"),
        ("QualityMom_Stocks", "Phase B: Quality+Mom Stocks"),
        ("AlphaEngine", "Phase A: ETF V3"),
        ("SPY_BuyHold", "SPY Buy & Hold"),
        ("Balanced_60_40", "60/40 Benchmark"),
    ]:
        ax.plot(eq_curves.index, eq_curves[col], label=lbl, linewidth=2.0 if "Combined" in col else 1.4)
    ax.set_title("Phase B & Combined Institutional Portfolio Equity Curves (Net of 10 bps/side)")
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "phase_b_equity_curve.png", dpi=140)
    plt.close(fig)

    # Tearsheet markdown
    ts_lines = [
        "# Phase B Tearsheet — Quality + Momentum Equities (SEC EDGAR Point-in-Time)",
        "",
        f"- **Evaluation Window:** `{eval_dates[0].date()}` to `{eval_dates[-1].date()}`",
        f"- **Transaction Costs:** `10 bps` per side, strict `t` signal → `t+1` execution",
        f"- **Phase B Turnover:** `{pb_turnover:.2f}x/yr`",
        FUNDAMENTALS_BASIS_LINE,
        "",
        "| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for col in ("Combined_60_40", "QualityMom_Stocks", "AlphaEngine", "SPY_BuyHold", "Balanced_60_40"):
        m = metrics[col]
        ts_lines.append(
            f"| **{col}** | {m['cagr']*100:.2f}% | {m['ann_vol']*100:.2f}% | "
            f"{m['sharpe']:.2f} | {m['calmar']:.2f} | {m['max_drawdown']*100:.2f}% |"
        )
    ts_lines.extend(
        [
            "",
            "> **Universe:** the 20 largest S&P 500 companies on each date, from the index holdings filed with the SEC, so no "
            "stock is chosen in hindsight. SEC fundamentals are keyed by `filed_date` (zero look-ahead).",
            "",
            "![Phase B Equity Curve](phase_b_equity_curve.png)",
        ]
    )
    (OUTPUT_DIR / "phase_b_tearsheet.md").write_text("\n".join(ts_lines) + "\n")

    # Combined order sheet ($10,000 paper portfolio: 60% ETF V3 + 40% Phase B Stocks)
    combined_weights: dict[str, float] = {}
    for t, w in res_a.last_snapshot.weights.items():
        if w > 1e-4:
            combined_weights[t] = combined_weights.get(t, 0.0) + 0.60 * w
    for t, w in last_w_dict.items():
        if w > 1e-4:
            combined_weights[t] = combined_weights.get(t, 0.0) + 0.40 * w

    as_of_str = str(res_a.last_snapshot.as_of_date.date())
    os_lines = [
        f"# Combined Institutional Order Sheet (60% ETF V3 / 40% Stocks) — Monthly Signal of {as_of_str}",
        "",
        f"- **Portfolio Value (Paper):** `$10,000.00`",
        f"- **Phase A Regime:** `{res_a.last_snapshot.regime_label}` | **Phase B Regime:** `{last_regime}`",
        "",
        "| Ticker | Target % | Target USD | Est. Shares | Last Close | Sleeve / Note |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for t, w in sorted(combined_weights.items(), key=lambda kv: kv[1], reverse=True):
        last_px = float(combined_px[t].dropna().iloc[-1]) if t in combined_px.columns else float(etf_px[t].dropna().iloc[-1])
        notional = w * 10_000.0
        shares = notional / last_px if last_px > 0 else 0.0
        note = f"Phase B (score={last_scores[t]:.2f})" if t in last_scores else "Phase A / Safe Harbor"
        os_lines.append(f"| **{t}** | {w*100:.1f}% | ${notional:,.2f} | {shares:.3f} | ${last_px:.2f} | {note} |")
    os_lines.extend(["", "> *Human-in-the-loop mode: review weights and execute manually or in paper trading only.*"])
    (OUTPUT_DIR / "phase_b_order_sheet.md").write_text("\n".join(os_lines) + "\n")


if __name__ == "__main__":
    run_phase_b_pipeline()
