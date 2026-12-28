"""Stress & robustness tests of V7.

1. Timing luck (ETF engine, since 2011): rebalance on trading-day offset [0, 5, 10, 15] of each month.
2. Transaction costs (ETF engine, since 2011): [0, 10, 25, 50] bps per side.
3. Block-bootstrap Monte Carlo (1,000 5-year paths, 21-day blocks) of the whole strategy: V7, SPY and a plain 60/40.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quant_engine.backtest import compute_performance_metrics, run_backtest
from quant_engine.edgar_client import FUNDAMENTALS_BASIS_LINE
from quant_engine.schemas import FULL_UNIVERSE, SAFE_ASSET, StrategyConfig
from quant_engine.signals import compute_target_weights_as_of
from quant_engine.storage import load_macro_wide, load_prices_wide
from quant_engine.v7 import run_v7

OUTPUT_DIR = Path("output")


def _offset_rebalance_dates(index: pd.DatetimeIndex, day_offset: int) -> set[pd.Timestamp]:
    """Return the `day_offset`-th trading day of each calendar month (0-indexed)."""
    dates: set[pd.Timestamp] = set()
    grouped = pd.Series(index, index=index).groupby(index.to_period("M"))
    for _, grp in grouped:
        idx = min(day_offset, len(grp) - 1)
        dates.add(grp.iloc[idx])
    return dates


def _run_etf_engine_with_day_offset(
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
    macro_wide = load_macro_wide()

    lines: list[str] = [
        "# V7 — Stress & Robustness Report",
        "",
        FUNDAMENTALS_BASIS_LINE,
        "",
        "## Test 1 — Timing Luck (ETF engine, 60% of V7, since 2011)",
        "",
        "| Day Offset | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    # Test 1: Timing luck
    t1_rows: list[dict[str, float]] = []
    for offset in (0, 5, 10, 15):
        m = _run_etf_engine_with_day_offset(etf_px, macro_wide, day_offset=offset)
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
            "## Test 2 — Transaction Costs (ETF engine, 60% of V7, since 2011)",
            "",
            "| Tx Cost (bps/side) | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown | Total Tx Drag |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for bps in (0, 10, 25, 50):
        res = run_backtest(etf_px, macro_wide, cfg=StrategyConfig(tx_cost_bps=float(bps)))
        m = res.metrics["AlphaEngine"]
        lines.append(
            f"| {bps} | {m['cagr']*100:.2f}% | {m['ann_vol']*100:.2f}% | "
            f"{m['sharpe']:.2f} | {m['calmar']:.2f} | {m['max_drawdown']*100:.2f}% | {res.total_tx_cost_pct*100:.2f}% |"
        )
    lines.append("")

    # Test 3: Block-Bootstrap Monte Carlo
    returns = run_v7().returns
    lines.extend(
        [
            f"## Test 3 — Block-Bootstrap Monte Carlo (1,000 Paths × 5 Years, 21-Day Blocks, data since {returns.index[0].year})",
            "",
            "| Strategy | CAGR (5th / 50th / 95th) | Sharpe (5th / 50th / 95th) | MaxDD (95th Worst / 50th / 5th Best) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for name in ("V7", "SPY_BuyHold", "Balanced_60_40"):
        mc = _block_bootstrap_mc(returns[name])
        lines.append(
            f"| **{name}** | {' / '.join(f'{x*100:.2f}%' for x in mc['cagr'].values())} | "
            f"{' / '.join(f'{x:.2f}' for x in mc['sharpe'].values())} | "
            f"{' / '.join(f'{x*100:.2f}%' for x in mc['max_dd'].values())} |"
        )
    lines.append("")

    report = "\n".join(lines)
    (OUTPUT_DIR / "stress_test_report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
