"""V5 Sector-Neutral 4-Factor Backtest backed by Point-in-Time S&P 500 SEC EDGAR fundamentals.

At each month-end `t`:
  - `momentum_z`: cross-sectional Z-score of blended 3m/6m/12-1m risk-adjusted return.
  - `sector_quality_z`: within-GICS-sector Z-score of mean(operating_margin, roa, equity_ratio).
  - `ocf_quality_z`: within-GICS-sector Z-score of ocf_to_assets.
  - `low_vol_z`: cross-sectional Z-score of -vol_63d.
  - `composite_score = 0.40 * momentum_z + 0.30 * sector_quality_z + 0.15 * ocf_quality_z + 0.15 * low_vol_z`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant_engine.backtest import _month_end_trading_dates, compute_performance_metrics
from quant_engine.edgar_client import FUNDAMENTALS_BASIS_LINE
from quant_engine.schemas import SAFE_ASSET
from quant_engine.sp500_history import load_companies, load_history_fundamentals, load_history_prices, load_members
from quant_engine.sp500_v6_level1 import UNIVERSE_LINE, _run_backtest_variant
from quant_engine.storage import load_macro_wide, load_prices_wide

OUTPUT_DIR = Path("output")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    px_wide = load_history_prices()
    fund_df = load_history_fundamentals()
    etf_px = load_prices_wide()

    # Start evaluation after 252 trading days warmup
    eval_months = [d for d in sorted(_month_end_trading_dates(px_wide.index)) if px_wide.index.get_loc(d) >= 253]
    last_dt = eval_months[-1]
    daily_dates = px_wide.index[px_wide.index >= eval_months[0]]
    strat_s, last_table, _, _ = _run_backtest_variant(
        "v5", px_wide, fund_df, load_members(), load_companies(), etf_px, load_macro_wide(), eval_months, daily_dates
    )
    spy_s = etf_px["SPY"].pct_change().reindex(daily_dates).fillna(0.0)
    rf_s = etf_px[SAFE_ASSET].pct_change().reindex(daily_dates).fillna(0.0)

    m_strat = compute_performance_metrics(strat_s, rf_returns=rf_s)
    m_spy = compute_performance_metrics(spy_s, rf_returns=rf_s)

    lines = [
        "# V5 S&P 500 Sector-Neutral 4-Factor Tearsheet (SEC EDGAR Point-in-Time)",
        "",
        f"- **Evaluation Window:** `{daily_dates[0].date()}` to `{daily_dates[-1].date()}`",
        f"- **SEC Companies in Panel:** `{fund_df['ticker'].nunique()}`",
        "- **Tx Cost:** `10 bps`/side | `vol_63d <= 65%` | `max_per_sector=3` | `15%` Ledoit-Wolf Vol Target",
        UNIVERSE_LINE,
        FUNDAMENTALS_BASIS_LINE,
        "",
        "| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **SP500_V5_EDGAR_4Factor** | {m_strat['cagr']*100:.2f}% | {m_strat['ann_vol']*100:.2f}% | {m_strat['sharpe']:.2f} | {m_strat['calmar']:.2f} | {m_strat['max_drawdown']*100:.2f}% |",
        f"| **SPY_BuyHold** | {m_spy['cagr']*100:.2f}% | {m_spy['ann_vol']*100:.2f}% | {m_spy['sharpe']:.2f} | {m_spy['calmar']:.2f} | {m_spy['max_drawdown']*100:.2f}% |",
        "",
    ]

    if last_table is not None and not last_table.empty:
        top15_csv = pd.DataFrame(
            {
                "Ticker": last_table["ticker"],
                "Sector": last_table["sector"],
                "Composite_Score": last_table["composite_score"].round(3),
                "Mom_12m_pct": (last_table["mom_12m"] * 100).round(2),
                "Op_Margin_pct": (last_table["operating_margin"] * 100).round(2),
                "ROA_pct": (last_table["roa"] * 100).round(2),
                "OCF_Assets_pct": (last_table["ocf_to_assets"] * 100).round(2),
                "Vol_63d_pct": (last_table["vol_63d"] * 100).round(2),
                "Target_Weight_pct": last_table["target_weight_pct"],
            }
        )
        top15_csv.to_csv(OUTPUT_DIR / "v5_sp500_edgar_top15.csv", index=False)

        lines.extend(
            [
                f"## Top 15 S&P 500 Companies (As of {last_dt.date()})",
                "",
                "| Ticker | Sector | Score | 12m Mom % | Op Margin % | ROA % | OCF/Assets % | 63d Vol % | Target Wt % |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for _, r in top15_csv.iterrows():
            lines.append(
                f"| **{r['Ticker']}** | {r['Sector']} | {r['Composite_Score']:.3f} | "
                f"{r['Mom_12m_pct']:.1f}% | {r['Op_Margin_pct']:.1f}% | {r['ROA_pct']:.1f}% | "
                f"{r['OCF_Assets_pct']:.1f}% | {r['Vol_63d_pct']:.1f}% | {r['Target_Weight_pct']:.2f}% |"
            )

    report = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "v5_sp500_edgar_tearsheet.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
