"""Human-in-the-loop Monthly Rebalance Order Sheet generator (zero automated real-money execution)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quant_engine.schemas import (
    FULL_UNIVERSE,
    MonthlyOrderSheet,
    OrderRecommendation,
    SAFE_ASSET,
    StrategyConfig,
)
from quant_engine.signals import SignalSnapshot, compute_target_weights_as_of

DEFAULT_ORDER_JSON = Path("output/monthly_order_sheet.json")
DEFAULT_ORDER_MD = Path("output/monthly_order_sheet.md")


def generate_monthly_order_sheet(
    prices_wide: pd.DataFrame,
    macro_wide: pd.DataFrame | None = None,
    portfolio_value_usd: float = 10_000.0,
    current_weights: dict[str, float] | None = None,
    cfg: StrategyConfig | None = None,
    signal: SignalSnapshot | None = None,
    target_weights: dict[str, float] | None = None,
) -> MonthlyOrderSheet:
    """Generate an auditable order sheet for human review or paper execution.

    Pass the backtest's `last_snapshot` and `final_weights` to get the portfolio it holds now. Without them, the sheet
    is a new signal as of the last price.
    """
    cfg = cfg or StrategyConfig()
    px = prices_wide[list(FULL_UNIVERSE)].dropna().sort_index()
    as_of = px.index[-1]
    snap = signal or compute_target_weights_as_of(px, macro_wide, as_of, cfg)
    targets = target_weights or snap.weights

    cur_w = current_weights or {t: (1.0 if t == SAFE_ASSET else 0.0) for t in FULL_UNIVERSE}
    orders: list[OrderRecommendation] = []

    for ticker in FULL_UNIVERSE:
        tw = round(float(targets.get(ticker, 0.0)), 4)
        cw = round(float(cur_w.get(ticker, 0.0)), 4)
        dw = round(tw - cw, 4)
        if tw == 0.0 and cw == 0.0:
            continue

        last_close = float(px[ticker].iloc[-1])
        target_usd = round(tw * portfolio_value_usd, 2)
        delta_usd = round(dw * portfolio_value_usd, 2)
        est_shares = round(abs(delta_usd) / last_close, 4) if last_close > 0 else 0.0

        if dw > 0.005:
            action = "BUY"
        elif dw < -0.005:
            action = "SELL"
        else:
            action = "HOLD"

        if ticker == SAFE_ASSET:
            reason = f"Defensive Cash/T-Bill allocation ({snap.regime_label})"
        elif tw > 0:
            score = snap.scores.get(ticker, 0.0)
            reason = f"Top-{cfg.top_k} risk-adjusted momentum (score={score:.2f}), above 200d SMA"
        else:
            reason = "Exited: fell out of Top-K momentum or breached 200d trend gate"

        orders.append(
            OrderRecommendation(
                ticker=ticker,
                action=action,
                target_weight=tw,
                current_weight=cw,
                delta_weight=dw,
                target_notional_usd=target_usd,
                delta_notional_usd=delta_usd,
                est_shares=est_shares,
                last_close=round(last_close, 2),
                reason=reason,
            )
        )

    orders.sort(key=lambda o: (-o.target_weight, o.ticker))

    return MonthlyOrderSheet(
        as_of_date=as_of.date(),
        signal_date=snap.as_of_date.date(),
        generated_at=datetime.now(timezone.utc),
        portfolio_value_usd=portfolio_value_usd,
        regime_label=snap.regime_label,  # type: ignore[arg-type]
        vix_level=round(snap.vix_level, 2) if snap.vix_level is not None else None,
        yield_curve_10y2y=round(snap.yield_curve_10y2y, 2) if snap.yield_curve_10y2y is not None else None,
        realized_portfolio_vol_est=snap.est_portfolio_vol,
        cash_proxy_weight=round(targets[SAFE_ASSET], 4),
        orders=orders,
    )


def export_order_sheet(
    sheet: MonthlyOrderSheet,
    json_path: Path = DEFAULT_ORDER_JSON,
    md_path: Path = DEFAULT_ORDER_MD,
) -> tuple[Path, Path]:
    """Write order sheet as machine-readable JSON and human-readable Markdown."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(
        json.dumps(sheet.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )

    lines = [
        f"# Monthly Rebalance Order Sheet — As of {sheet.as_of_date}",
        "",
        f"- **Last Monthly Signal:** `{sheet.signal_date}`",
        f"- **Regime:** `{sheet.regime_label}`",
        f"- **Portfolio Value (Paper):** `${sheet.portfolio_value_usd:,.2f}`",
        f"- **VIX (FRED):** `{sheet.vix_level}` | **10Y-2Y Yield Spread:** `{sheet.yield_curve_10y2y}`",
        f"- **Est. Portfolio Vol (Ann.):** `{sheet.realized_portfolio_vol_est:.1%}` | **Cash/SHY Weight:** `{sheet.cash_proxy_weight:.1%}`",
        "",
        "| Ticker | Action | Target % | Current % | Delta USD | Est. Shares | Last Close | Reason |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for o in sheet.orders:
        lines.append(
            f"| **{o.ticker}** | `{o.action}` | {o.target_weight:.1%} | {o.current_weight:.1%} | "
            f"${o.delta_notional_usd:+,.2f} | {o.est_shares:.3f} | ${o.last_close:.2f} | {o.reason} |"
        )
    lines.append("")
    lines.append("> *Human-in-the-loop mode: review weights and execute manually or in paper trading only.*")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
