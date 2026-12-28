"""End-to-end Quant Alpha Engine pipeline: DuckDB -> Backtest -> Robustness -> Order Sheet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from quant_engine.backtest import run_backtest, run_robustness_grid
from quant_engine.data import ingest_all_market_data
from quant_engine.order_sheet import export_order_sheet, generate_monthly_order_sheet
from quant_engine.reporting import plot_tearsheet, write_tearsheet_markdown
from quant_engine.schemas import StrategyConfig
from quant_engine.storage import (
    DEFAULT_DB_PATH,
    load_macro_wide,
    load_prices_wide,
    missing_tables,
    record_paper_order_sheet,
)


def run_full_pipeline(
    refresh_data: bool = False,
    portfolio_value_usd: float = 10_000.0,
    db_path: Path = DEFAULT_DB_PATH,
    cfg: StrategyConfig | None = None,
) -> dict[str, Any]:
    """Run full point-in-time backtest, robustness grid, tearsheet, and paper order sheet."""
    cfg = cfg or StrategyConfig()
    if refresh_data or missing_tables(("market_prices_daily", "macro_fred_daily"), db_path):
        ingest_all_market_data(db_path=db_path)

    prices_wide = load_prices_wide(db_path=db_path)
    macro_wide = load_macro_wide(db_path=db_path)

    res = run_backtest(prices_wide, macro_wide, cfg=cfg)
    robust_df = run_robustness_grid(prices_wide, macro_wide, tx_cost_bps=cfg.tx_cost_bps)

    chart_path = plot_tearsheet(res)
    report_path = write_tearsheet_markdown(res, robust_df)

    order_sheet = generate_monthly_order_sheet(
        prices_wide,
        macro_wide,
        portfolio_value_usd=portfolio_value_usd,
        cfg=cfg,
        signal=res.last_snapshot,
        target_weights=res.final_weights,
    )
    json_path, md_path = export_order_sheet(order_sheet)
    logged_rows = record_paper_order_sheet(order_sheet, db_path=db_path)

    return {
        "metrics": res.metrics,
        "stress_regimes": res.stress_regimes,
        "avg_annual_turnover": res.avg_annual_turnover,
        "total_tx_cost_pct": res.total_tx_cost_pct,
        "order_sheet_regime": order_sheet.regime_label,
        "order_sheet_date": str(order_sheet.as_of_date),
        "paper_orders_logged": logged_rows,
        "chart_path": str(chart_path),
        "report_path": str(report_path),
        "order_sheet_json": str(json_path),
        "order_sheet_md": str(md_path),
    }


def main() -> None:
    out = run_full_pipeline(refresh_data=False)
    print("=== ALPHA ENGINE SUMMARY ===")
    for k, m in out["metrics"].items():
        print(
            f"{k:16s} | CAGR={m['cagr']:.2%} | Vol={m['ann_vol']:.2%} | "
            f"Sharpe={m['sharpe']:.2f} | Calmar={m['calmar']:.2f} | MaxDD={m['max_drawdown']:.2%}"
        )
    print(f"Turnover: {out['avg_annual_turnover']:.2f}x/yr | Tx Cost Drag: {out['total_tx_cost_pct']:.2%}")
    print(f"Order Sheet ({out['order_sheet_date']}): regime={out['order_sheet_regime']} -> {out['order_sheet_md']}")


if __name__ == "__main__":
    main()
