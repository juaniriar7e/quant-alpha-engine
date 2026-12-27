"""Institutional 4-Part Stress & Robustness Suite on 2011–2026 DuckDB data.

1. Timing Luck Test (Phase A ETF V3): rebalance on trading-day offset [0, 5, 10, 15] of each month.
2. Transaction Cost Stress Test (Phase A ETF V3): [0, 10, 25, 50] bps per side.
3. Survivorship Bias Stress Test (Phase B Stocks): add 8 fallen ex-giants (28 stocks total).
4. Block-Bootstrap Monte Carlo (1,000 5-year paths, 21-day blocks): AlphaEngine V3 vs SPY_BuyHold.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from quant_engine.backtest import _month_end_trading_dates, compute_performance_metrics, run_backtest
from quant_engine.edgar_client import (
    EQUITY_UNIVERSE,
    SEC_FACTS_URL_TMPL,
    _http_get_json,
    fetch_ticker_to_cik,
    load_equity_prices_wide,
    FUNDAMENTALS_BASIS_LINE,
    load_fundamentals,
    parse_company_fundamentals,
)
from quant_engine.phase_b import compute_phase_b_weights_as_of
from quant_engine.schemas import FULL_UNIVERSE, SAFE_ASSET, StrategyConfig
from quant_engine.signals import compute_target_weights_as_of
from quant_engine.storage import load_macro_wide, load_prices_wide

OUTPUT_DIR = Path("output")
FALLEN_GIANTS: tuple[str, ...] = ("INTC", "WBA", "BA", "IBM", "PFE", "DIS", "PYPL", "GE")


def _offset_rebalance_dates(index: pd.DatetimeIndex, day_offset: int) -> set[pd.Timestamp]:
    """Return the `day_offset`-th trading day of each calendar month (0-indexed)."""
    dates: set[pd.Timestamp] = set()
    grouped = pd.Series(index, index=index).groupby(index.to_period("M"))
    for _, grp in grouped:
        idx = min(day_offset, len(grp) - 1)
        dates.add(grp.iloc[idx])
    return dates


def _run_v3_with_day_offset(
    prices_wide: pd.DataFrame,
    macro_wide: pd.DataFrame | None,
    day_offset: int,
    cfg: StrategyConfig | None = None,
    warmup_days: int = 260,
) -> dict[str, float]:
    cfg = cfg or StrategyConfig()
    px = prices_wide[list(FULL_UNIVERSE)].dropna().sort_index()
    daily_rets = px.pct_change().fillna(0.0)
    dates = px.index
    rebal_dates = _offset_rebalance_dates(dates, day_offset)

    eligible = [d for d in dates[warmup_days:] if d in rebal_dates]
    first_dt = eligible[0]
    start_idx = dates.get_loc(first_dt)

    last_snap = compute_target_weights_as_of(px, macro_wide, first_dt, cfg)
    current_w = np.array([last_snap.weights[t] for t in FULL_UNIVERSE], dtype=float)
    pending_w: np.ndarray | None = None
    tx_rate = cfg.tx_cost_bps / 10_000.0

    strat_rets: list[float] = []
    shy_rets: list[float] = []
    eval_dates: list[pd.Timestamp] = []
    shy_i = FULL_UNIVERSE.index(SAFE_ASSET)

    for i in range(start_idx + 1, len(dates)):
        dt = dates[i]
        r_vec = daily_rets.iloc[i].to_numpy(dtype=float)
        tx_cost = 0.0
        if pending_w is not None:
            tx_cost = float(np.abs(pending_w - current_w).sum()) * tx_rate
            current_w = pending_w.copy()
            pending_w = None
        net_r = float(np.dot(current_w, r_vec)) - tx_cost
        eval_dates.append(dt)
        strat_rets.append(net_r)
        shy_rets.append(float(r_vec[shy_i]))

        grown = current_w * (1.0 + r_vec)
        if grown.sum() > 0:
            current_w = grown / grown.sum()

        if dt in rebal_dates:
            snap = compute_target_weights_as_of(
                px, macro_wide, dt, cfg, prev_satellite_holdings=set(last_snap.satellite_holdings)
            )
            pending_w = np.array([snap.weights[t] for t in FULL_UNIVERSE], dtype=float)
            last_snap = snap

    ret_s = pd.Series(strat_rets, index=pd.DatetimeIndex(eval_dates))
    rf_s = pd.Series(shy_rets, index=pd.DatetimeIndex(eval_dates))
    return compute_performance_metrics(ret_s, rf_returns=rf_s)


def _fetch_fallen_giants_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch SEC EDGAR fundamentals and yfinance prices for the 8 fallen ex-giants."""
    cik_map = fetch_ticker_to_cik()
    fund_frames: list[pd.DataFrame] = []
    for ticker in FALLEN_GIANTS:
        cik = cik_map.get(ticker)
        if cik is None:
            continue
        try:
            facts = _http_get_json(SEC_FACTS_URL_TMPL.format(cik=cik))
            df = parse_company_fundamentals(ticker, facts)
            if not df.empty:
                fund_frames.append(df)
                print(f"[STRESS] EDGAR {ticker}: {len(df)} rows")
        except Exception as exc:
            print(f"[STRESS] EDGAR error {ticker}: {exc}")
        time.sleep(0.15)
    fallen_fund = pd.concat(fund_frames, ignore_index=True) if fund_frames else pd.DataFrame()

    raw = yf.download(
        list(FALLEN_GIANTS),
        start="2010-01-01",
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    fallen_px = close.sort_index().ffill()
    return fallen_px, fallen_fund


def _run_phase_b_for_universe(
    universe: tuple[str, ...],
    eq_px: pd.DataFrame,
    etf_px: pd.DataFrame,
    fund_df: pd.DataFrame,
    macro_wide: pd.DataFrame | None,
    eval_dates: pd.DatetimeIndex,
    alpha_rets: pd.Series,
    shy_rets: pd.Series,
) -> tuple[dict[str, float], dict[str, float]]:
    """Run Phase B backtest on an arbitrary equity universe."""
    import quant_engine.phase_b as pb_mod

    orig_u = pb_mod.EQUITY_UNIVERSE
    pb_mod.EQUITY_UNIVERSE = universe
    try:
        all_tickers = list(universe) + ["IEF", SAFE_ASSET]
        combined_px = pd.concat([eq_px[list(universe)], etf_px[["IEF", SAFE_ASSET]]], axis=1).reindex(etf_px.index).ffill()
        daily_rets = combined_px[all_tickers].pct_change().fillna(0.0)
        month_ends = _month_end_trading_dates(etf_px.index)
        tx_rate = 10.0 / 10_000.0

        w_dict, _, selected, _ = compute_phase_b_weights_as_of(
            eq_px, etf_px, fund_df, macro_wide, eval_dates[0]
        )
        current_w = np.array([w_dict.get(t, 0.0) for t in all_tickers], dtype=float)
        pending_w: np.ndarray | None = None
        prev_sel = set(selected)
        pb_rets: list[float] = []

        for dt in eval_dates:
            r_vec = daily_rets.loc[dt].to_numpy(dtype=float)
            tx_cost = 0.0
            if pending_w is not None:
                tx_cost = float(np.abs(pending_w - current_w).sum()) * tx_rate
                current_w = pending_w.copy()
                pending_w = None
            pb_rets.append(float(np.dot(current_w, r_vec)) - tx_cost)
            grown = current_w * (1.0 + r_vec)
            if grown.sum() > 0:
                current_w = grown / grown.sum()
            if dt in month_ends:
                w_dict, _, selected, _ = compute_phase_b_weights_as_of(
                    eq_px, etf_px, fund_df, macro_wide, dt, prev_holdings=prev_sel
                )
                pending_w = np.array([w_dict.get(t, 0.0) for t in all_tickers], dtype=float)
                prev_sel = set(selected)

        pb_s = pd.Series(pb_rets, index=eval_dates)
        comb_s = 0.60 * alpha_rets + 0.40 * pb_s
        return (
            compute_performance_metrics(pb_s, rf_returns=shy_rets),
            compute_performance_metrics(comb_s, rf_returns=shy_rets),
        )
    finally:
        pb_mod.EQUITY_UNIVERSE = orig_u


def _block_bootstrap_mc(
    returns: pd.Series,
    n_paths: int = 1000,
    horizon_days: int = 1260,
    block_size: int = 21,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    arr = returns.dropna().to_numpy(dtype=float)
    n = len(arr)
    n_blocks = int(np.ceil(horizon_days / block_size))
    max_start = n - block_size

    cagrs = np.empty(n_paths)
    sharpes = np.empty(n_paths)
    max_dds = np.empty(n_paths)

    for i in range(n_paths):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        path = np.concatenate([arr[s : s + block_size] for s in starts])[:horizon_days]
        eq = np.cumprod(1.0 + path)
        cagrs[i] = eq[-1] ** (252.0 / horizon_days) - 1.0
        std = path.std(ddof=1)
        sharpes[i] = (path.mean() / std) * np.sqrt(252.0) if std > 0 else 0.0
        peak = np.maximum.accumulate(eq)
        max_dds[i] = (eq / peak - 1.0).min()

    return {
        "cagr": {
            "p05": float(np.percentile(cagrs, 5)),
            "p50": float(np.percentile(cagrs, 50)),
            "p95": float(np.percentile(cagrs, 95)),
        },
        "sharpe": {
            "p05": float(np.percentile(sharpes, 5)),
            "p50": float(np.percentile(sharpes, 50)),
            "p95": float(np.percentile(sharpes, 95)),
        },
        "max_dd": {
            "worst_p95": float(np.percentile(max_dds, 5)),
            "p50": float(np.percentile(max_dds, 50)),
            "best_p05": float(np.percentile(max_dds, 95)),
        },
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    etf_px = load_prices_wide()
    eq_px = load_equity_prices_wide()
    fund_df = load_fundamentals()
    macro_wide = load_macro_wide()

    lines: list[str] = [
        "# Institutional 4-Part Stress & Robustness Report",
        "",
        FUNDAMENTALS_BASIS_LINE,
        "",
        "## Test 1 — Timing Luck Test (Phase A ETF V3)",
        "",
        "| Day Offset | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    # Test 1: Timing luck
    t1_rows: list[dict[str, float]] = []
    for offset in (0, 5, 10, 15):
        m = _run_v3_with_day_offset(etf_px, macro_wide, day_offset=offset)
        t1_rows.append(m)
        lines.append(
            f"| {offset} | {m['cagr']*100:.2f}% | {m['ann_vol']*100:.2f}% | "
            f"{m['sharpe']:.2f} | {m['calmar']:.2f} | {m['max_drawdown']*100:.2f}% |"
        )
    cagr_std = float(np.std([r["cagr"] for r in t1_rows], ddof=1))
    sharpe_std = float(np.std([r["sharpe"] for r in t1_rows], ddof=1))
    lines.append(f"| **Std Dev** | **{cagr_std*100:.2f}%** | — | **{sharpe_std:.3f}** | — | — |")
    lines.append("")

    # Test 2: Transaction Cost Stress Test
    lines.extend(
        [
            "## Test 2 — Transaction Cost Stress Test (Phase A ETF V3)",
            "",
            "| Tx Cost (bps/side) | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown | Total Tx Drag |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    res_base = None
    for bps in (0, 10, 25, 50):
        res = run_backtest(etf_px, macro_wide, cfg=StrategyConfig(tx_cost_bps=float(bps)))
        if bps == 10:
            res_base = res
        m = res.metrics["AlphaEngine"]
        lines.append(
            f"| {bps} | {m['cagr']*100:.2f}% | {m['ann_vol']*100:.2f}% | "
            f"{m['sharpe']:.2f} | {m['calmar']:.2f} | {m['max_drawdown']*100:.2f}% | {res.total_tx_cost_pct*100:.2f}% |"
        )
    lines.append("")

    # Test 3: Survivorship Bias Stress Test
    assert res_base is not None
    eval_dates = res_base.daily_returns.index
    alpha_rets = res_base.daily_returns["AlphaEngine"]
    shy_rets = res_base.daily_returns["SHY_Cash"]

    pb20_m, comb20_m = _run_phase_b_for_universe(
        EQUITY_UNIVERSE, eq_px, etf_px, fund_df, macro_wide, eval_dates, alpha_rets, shy_rets
    )
    fallen_px, fallen_fund = _fetch_fallen_giants_data()
    avail_fallen = tuple(t for t in FALLEN_GIANTS if t in fallen_px.columns)
    universe_28 = (*EQUITY_UNIVERSE, *avail_fallen)
    eq_px_28 = pd.concat([eq_px, fallen_px[list(avail_fallen)]], axis=1).sort_index().ffill()
    fund_28 = pd.concat([fund_df, fallen_fund], ignore_index=True)

    pb28_m, comb28_m = _run_phase_b_for_universe(
        universe_28, eq_px_28, etf_px, fund_28, macro_wide, eval_dates, alpha_rets, shy_rets
    )
    lines.extend(
        [
            "## Test 3 — Survivorship Bias Stress Test (Phase B Stocks: 20 vs 28 Universe)",
            "",
            f"Added fallen ex-giants: `{', '.join(avail_fallen)}`",
            "",
            "| Portfolio | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| **Phase B (20 stocks)** | {pb20_m['cagr']*100:.2f}% | {pb20_m['ann_vol']*100:.2f}% | {pb20_m['sharpe']:.2f} | {pb20_m['calmar']:.2f} | {pb20_m['max_drawdown']*100:.2f}% |",
            f"| **Phase B (28 stocks w/ fallen)** | {pb28_m['cagr']*100:.2f}% | {pb28_m['ann_vol']*100:.2f}% | {pb28_m['sharpe']:.2f} | {pb28_m['calmar']:.2f} | {pb28_m['max_drawdown']*100:.2f}% |",
            f"| **Combined 60/40 (20 stocks)** | {comb20_m['cagr']*100:.2f}% | {comb20_m['ann_vol']*100:.2f}% | {comb20_m['sharpe']:.2f} | {comb20_m['calmar']:.2f} | {comb20_m['max_drawdown']*100:.2f}% |",
            f"| **Combined 60/40 (28 stocks w/ fallen)** | {comb28_m['cagr']*100:.2f}% | {comb28_m['ann_vol']*100:.2f}% | {comb28_m['sharpe']:.2f} | {comb28_m['calmar']:.2f} | {comb28_m['max_drawdown']*100:.2f}% |",
            "",
            f"- **Phase B Survivorship Drag (CAGR):** `{(pb28_m['cagr'] - pb20_m['cagr'])*100:+.2f}%`",
            f"- **Combined 60/40 Survivorship Drag (CAGR):** `{(comb28_m['cagr'] - comb20_m['cagr'])*100:+.2f}%`",
            "",
        ]
    )

    # Test 4: Block-Bootstrap Monte Carlo
    mc_alpha = _block_bootstrap_mc(res_base.daily_returns["AlphaEngine"])
    mc_spy = _block_bootstrap_mc(res_base.daily_returns["SPY_BuyHold"])
    lines.extend(
        [
            "## Test 4 — Block-Bootstrap Monte Carlo (1,000 Paths × 5 Years, 21-Day Blocks)",
            "",
            "| Strategy | CAGR (5th / 50th / 95th) | Sharpe (5th / 50th / 95th) | MaxDD (95th Worst / 50th / 5th Best) |",
            "| :--- | :---: | :---: | :---: |",
            f"| **AlphaEngine V3** | {mc_alpha['cagr']['p05']*100:.2f}% / {mc_alpha['cagr']['p50']*100:.2f}% / {mc_alpha['cagr']['p95']*100:.2f}% | "
            f"{mc_alpha['sharpe']['p05']:.2f} / {mc_alpha['sharpe']['p50']:.2f} / {mc_alpha['sharpe']['p95']:.2f} | "
            f"{mc_alpha['max_dd']['worst_p95']*100:.2f}% / {mc_alpha['max_dd']['p50']*100:.2f}% / {mc_alpha['max_dd']['best_p05']*100:.2f}% |",
            f"| **SPY_BuyHold** | {mc_spy['cagr']['p05']*100:.2f}% / {mc_spy['cagr']['p50']*100:.2f}% / {mc_spy['cagr']['p95']*100:.2f}% | "
            f"{mc_spy['sharpe']['p05']:.2f} / {mc_spy['sharpe']['p50']:.2f} / {mc_spy['sharpe']['p95']:.2f} | "
            f"{mc_spy['max_dd']['worst_p95']*100:.2f}% / {mc_spy['max_dd']['p50']*100:.2f}% / {mc_spy['max_dd']['best_p05']*100:.2f}% |",
            "",
        ]
    )

    report = "\n".join(lines)
    (OUTPUT_DIR / "stress_test_report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
