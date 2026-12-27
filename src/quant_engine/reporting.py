"""Institutional tearsheet chart and Markdown report generation."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quant_engine.backtest import BacktestResult

DEFAULT_CHART_PATH = Path("output/tearsheet_equity_drawdown.png")
DEFAULT_REPORT_PATH = Path("output/backtest_tearsheet.md")


def plot_tearsheet(res: BacktestResult, output_path: Path = DEFAULT_CHART_PATH) -> Path:
    """Create a 3-panel institutional tearsheet: Log Equity Curve, Drawdown, and Risk/Cash Allocation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    eq = res.equity_curves
    dd = eq / eq.cummax() - 1.0

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [2.2, 1.3, 1.0]}, sharex=True)
    fig.patch.set_facecolor("#FAF9F6")
    for ax in axes:
        ax.set_facecolor("#FAF9F6")
        ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel 1: Log Equity Curve
    axes[0].plot(eq.index, eq["AlphaEngine"], label="AlphaEngine (Net of 10bps)", color="#0F172A", linewidth=2.2)
    axes[0].plot(eq.index, eq["SPY_BuyHold"], label="SPY (Buy & Hold)", color="#2563EB", linewidth=1.5, alpha=0.85)
    axes[0].plot(eq.index, eq["Balanced_60_40"], label="60/40 (SPY/IEF)", color="#64748B", linewidth=1.4, linestyle="--")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Growth of $1 (Log)")
    axes[0].set_title(
        "Quant Alpha Engine — Out-of-Sample Walk-Forward Tearsheet (Net of Transaction Costs)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        loc="left",
    )
    axes[0].legend(frameon=False, loc="upper left")

    # Panel 2: Underwater Drawdown
    axes[1].fill_between(dd.index, dd["SPY_BuyHold"] * 100, 0, color="#2563EB", alpha=0.18, label="SPY Drawdown")
    axes[1].fill_between(dd.index, dd["AlphaEngine"] * 100, 0, color="#DC2626", alpha=0.35, label="AlphaEngine Drawdown")
    axes[1].plot(dd.index, dd["AlphaEngine"] * 100, color="#991B1B", linewidth=1.3)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].legend(frameon=False, loc="lower left")

    # Panel 3: Risk vs Cash (SHY) Exposure over time
    reg = res.regime_history
    axes[2].fill_between(reg.index, 0, reg["risk_weight"] * 100, step="post", color="#166534", alpha=0.55, label="Risk ETFs (%)")
    axes[2].fill_between(reg.index, reg["risk_weight"] * 100, 100, step="post", color="#CBD5E1", alpha=0.8, label="SHY Cash/T-Bills (%)")
    axes[2].set_ylabel("Allocation (%)")
    axes[2].set_ylim(0, 100)
    axes[2].legend(frameon=False, loc="lower left", ncol=2)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_tearsheet_markdown(
    res: BacktestResult,
    robustness_df: pd.DataFrame,
    output_path: Path = DEFAULT_REPORT_PATH,
) -> Path:
    """Write a complete institutional Markdown tearsheet report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    start_dt = res.equity_curves.index[0].date()
    end_dt = res.equity_curves.index[-1].date()

    lines = [
        f"# Quant Alpha Engine — Institutional Backtest Tearsheet ({start_dt} → {end_dt})",
        "",
        "## 1. Full-Period Performance (Net of 10 bps/side Transaction Costs, Zero Look-Ahead)",
        "",
        "| Strategy | CAGR | Ann. Vol | Sharpe (vs SHY) | Sortino | Calmar | Max Drawdown | Monthly Win Rate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in ("AlphaEngine", "SPY_BuyHold", "Balanced_60_40"):
        m = res.metrics[name]
        lines.append(
            f"| **{name}** | {m['cagr']:.2%} | {m['ann_vol']:.2%} | **{m['sharpe']:.2f}** | "
            f"{m['sortino']:.2f} | {m['calmar']:.2f} | {m['max_drawdown']:.2%} | {m['monthly_win_rate']:.1%} |"
        )

    lines.extend(
        [
            "",
            f"- **Avg. Annual One-Way Turnover:** `{res.avg_annual_turnover:.2f}x` | **Cumulative Tx Cost Drag:** `{res.total_tx_cost_pct:.2%}`",
            "",
            "## 2. Stress Regime Verification",
            "",
            "| Regime | AlphaEngine Return (MaxDD) | SPY Return (MaxDD) | 60/40 Return (MaxDD) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for reg_name, data in res.stress_regimes.items():
        a = data["AlphaEngine"]
        s = data["SPY_BuyHold"]
        b = data["Balanced_60_40"]
        lines.append(
            f"| **{reg_name}** | {a['total_return']:+.1%} ({a['max_drawdown']:.1%}) | "
            f"{s['total_return']:+.1%} ({s['max_drawdown']:.1%}) | {b['total_return']:+.1%} ({b['max_drawdown']:.1%}) |"
        )

    lines.extend(
        [
            "",
            "## 3. Parameter Robustness Grid (Anti-Overfitting Proof)",
            "",
            "| Top K | Target Vol | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown | Turnover |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, row in robustness_df.iterrows():
        lines.append(
            f"| {int(row['top_k'])} | {row['target_vol']:.0%} | {row['cagr']:.2%} | {row['ann_vol']:.2%} | "
            f"{row['sharpe']:.2f} | {row['calmar']:.2f} | {row['max_drawdown']:.2%} | {row['annual_turnover']:.2f}x |"
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
