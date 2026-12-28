"""Zero-lookahead monthly-rebalanced backtester, benchmarks, stress regimes, and robustness grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant_engine.market_calendar import is_last_session_of_month
from quant_engine.optimizer import apply_no_trade_band
from quant_engine.schemas import FULL_UNIVERSE, SAFE_ASSET, StrategyConfig
from quant_engine.signals import SignalSnapshot, compute_target_weights_as_of


@dataclass
class BacktestResult:
    """Complete daily equity curves, weights history, metrics, and stress-regime comparisons."""

    daily_returns: pd.DataFrame
    equity_curves: pd.DataFrame
    weights_history: pd.DataFrame
    regime_history: pd.DataFrame
    metrics: dict[str, dict[str, float]]
    stress_regimes: dict[str, dict[str, dict[str, float]]]
    last_snapshot: SignalSnapshot  # the latest monthly signal
    final_weights: dict[str, float]  # what the strategy holds from the last close on
    avg_annual_turnover: float
    total_tx_cost_pct: float
    circuit_breaker_triggers: int = 0


def compute_performance_metrics(
    returns: pd.Series,
    rf_returns: pd.Series | None = None,
) -> dict[str, float]:
    """Compute institutional risk-adjusted performance metrics from daily returns."""
    rets = returns.dropna()
    if len(rets) < 2:
        return {
            "cagr": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "max_drawdown": 0.0,
            "total_return": 0.0,
            "monthly_win_rate": 0.0,
        }

    equity = (1.0 + rets).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)
    n_years = len(rets) / 252.0
    cagr = float(equity.iloc[-1] ** (1.0 / max(n_years, 1e-6)) - 1.0)
    ann_vol = float(rets.std(ddof=1) * np.sqrt(252.0))

    if rf_returns is not None:
        rf = rf_returns.reindex(rets.index).fillna(0.0)
        excess = rets - rf
    else:
        excess = rets

    excess_std = float(excess.std(ddof=1))
    sharpe = float((excess.mean() / excess_std) * np.sqrt(252.0)) if excess_std > 0 else 0.0

    downside = excess[excess < 0.0]
    downside_std = float(np.sqrt((downside**2).mean())) if len(downside) > 0 else 0.0
    sortino = float((excess.mean() / downside_std) * np.sqrt(252.0)) if downside_std > 0 else 0.0

    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    max_dd = float(drawdown.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    monthly_rets = (1.0 + rets).resample("ME").prod() - 1.0
    monthly_win_rate = float((monthly_rets > 0).mean()) if len(monthly_rets) > 0 else 0.0

    return {
        "total_return": round(total_return, 4),
        "cagr": round(cagr, 4),
        "ann_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "max_drawdown": round(max_dd, 4),
        "monthly_win_rate": round(monthly_win_rate, 4),
    }


def _month_end_trading_dates(index: pd.DatetimeIndex, complete_only: bool = False) -> set[pd.Timestamp]:
    """Identify the final trading day of every calendar month in the index.

    With `complete_only`, the last date only counts if its month is over. Otherwise it always counts, which is meant
    for reports that rank stocks as of the latest close.
    """
    s = pd.Series(index, index=index)
    month_ends = set(s.resample("ME").last().dropna().tolist())
    if complete_only and len(index) and not is_last_session_of_month(index[-1]):
        month_ends.discard(index[-1])
    return month_ends


def run_backtest(
    prices_wide: pd.DataFrame,
    macro_wide: pd.DataFrame | None = None,
    cfg: StrategyConfig | None = None,
    warmup_days: int = 260,
) -> BacktestResult:
    """Execute strict zero-lookahead backtest: signal at month-end `t`, execute at `t+1`."""
    cfg = cfg or StrategyConfig()
    px = prices_wide[list(FULL_UNIVERSE)].dropna().sort_index()
    if len(px) <= warmup_days + 5:
        raise ValueError(f"Insufficient history for backtest: {len(px)} days.")

    daily_rets = px.pct_change().fillna(0.0)
    dates = px.index
    month_ends = _month_end_trading_dates(dates, complete_only=True)

    # Start trading at first month-end after warmup_days
    eligible_dates = [d for d in dates[warmup_days:] if d in month_ends]
    if not eligible_dates:
        raise ValueError("No eligible month-end rebalance dates found after warmup.")

    first_signal_date = eligible_dates[0]
    start_idx = dates.get_loc(first_signal_date)

    # Current drifted weights & pending target weights (executed next day t+1!)
    first_snap = compute_target_weights_as_of(px, macro_wide, first_signal_date, cfg)
    current_w = np.array([first_snap.weights[t] for t in FULL_UNIVERSE], dtype=float)
    pending_w: np.ndarray | None = None

    # 60/40 Benchmark (SPY / IEF monthly rebalanced)
    w_6040_target = np.zeros(len(FULL_UNIVERSE), dtype=float)
    spy_i = FULL_UNIVERSE.index("SPY")
    ief_i = FULL_UNIVERSE.index("IEF")
    shy_i = FULL_UNIVERSE.index(SAFE_ASSET)
    w_6040_target[spy_i] = 0.60
    w_6040_target[ief_i] = 0.40
    current_w_6040 = w_6040_target.copy()
    pending_6040 = False

    strat_rets: list[float] = []
    spy_rets: list[float] = []
    b6040_rets: list[float] = []
    shy_rets: list[float] = []
    eval_dates: list[pd.Timestamp] = []

    weight_rows: list[dict[str, Any]] = [
        {"date": first_signal_date, **first_snap.weights}
    ]
    regime_rows: list[dict[str, Any]] = [
        {
            "date": first_signal_date,
            "regime": first_snap.regime_label,
            "vix": first_snap.vix_level,
            "cash_weight": first_snap.weights[SAFE_ASSET],
            "risk_weight": 1.0 - first_snap.weights[SAFE_ASSET],
            "est_vol": first_snap.est_portfolio_vol,
        }
    ]
    last_snap = first_snap

    total_turnover = 0.0
    total_tx_cost = 0.0
    tx_rate = cfg.tx_cost_bps / 10_000.0
    cb_triggers = 0
    days_since_cb = cfg.cb_cooldown_days + 1
    equity_hist: list[float] = [1.0]
    vix_series = (
        macro_wide["VIXCLS"].reindex(dates).ffill()
        if macro_wide is not None and not macro_wide.empty and "VIXCLS" in macro_wide.columns
        else None
    )

    for i in range(start_idx + 1, len(dates)):
        dt = dates[i]
        r_vec = daily_rets.iloc[i].to_numpy(dtype=float)

        # Execute pending rebalance at open/close transition of day `t+1` before day's drift
        tx_cost_today = 0.0
        if pending_w is not None:
            one_way_turnover = float(np.abs(pending_w - current_w).sum() / 2.0)
            two_way_traded = float(np.abs(pending_w - current_w).sum())
            tx_cost_today = two_way_traded * tx_rate
            total_turnover += one_way_turnover
            total_tx_cost += tx_cost_today
            current_w = pending_w.copy()
            pending_w = None

        tx_cost_6040 = 0.0
        if pending_6040:
            traded_6040 = float(np.abs(w_6040_target - current_w_6040).sum())
            tx_cost_6040 = traded_6040 * tx_rate
            current_w_6040 = w_6040_target.copy()
            pending_6040 = False

        # Daily portfolio returns (net of transaction costs)
        gross_r = float(np.dot(current_w, r_vec))
        net_r = gross_r - tx_cost_today

        gross_6040 = float(np.dot(current_w_6040, r_vec))
        net_6040 = gross_6040 - tx_cost_6040

        eval_dates.append(dt)
        strat_rets.append(net_r)
        spy_rets.append(float(r_vec[spy_i]))
        b6040_rets.append(net_6040)
        shy_rets.append(float(r_vec[shy_i]))
        equity_hist.append(equity_hist[-1] * (1.0 + net_r))
        days_since_cb += 1

        # Drift weights naturally with market moves
        grown = current_w * (1.0 + r_vec)
        if grown.sum() > 0:
            current_w = grown / grown.sum()

        grown_6040 = current_w_6040 * (1.0 + r_vec)
        if grown_6040.sum() > 0:
            current_w_6040 = grown_6040 / grown_6040.sum()

        # At month-end close `dt`, compute new signal strictly <= `dt` to execute at `dt+1`
        if dt in month_ends:
            snap = compute_target_weights_as_of(
                px,
                macro_wide,
                dt,
                cfg,
                prev_satellite_holdings=set(last_snap.satellite_holdings),
            )
            cur_dict = {t: float(current_w[j]) for j, t in enumerate(FULL_UNIVERSE)}
            # Choose active defensive asset for absorbing no-trade-band residuals
            def_asset = SAFE_ASSET
            if cfg.defensive_bond_asset in px.columns and i >= 200:
                bond_s = px[cfg.defensive_bond_asset].iloc[i - 199 : i + 1]
                if float(bond_s.iloc[-1]) > float(bond_s.mean()):
                    def_asset = cfg.defensive_bond_asset
            banded_w = apply_no_trade_band(snap.weights, cur_dict, band=cfg.no_trade_band, defensive_asset=def_asset)
            pending_w = np.array([banded_w[t] for t in FULL_UNIVERSE], dtype=float)
            pending_6040 = True
            last_snap = snap
            weight_rows.append({"date": dt, **banded_w})
            regime_rows.append(
                {
                    "date": dt,
                    "regime": snap.regime_label,
                    "vix": snap.vix_level,
                    "cash_weight": banded_w[SAFE_ASSET],
                    "risk_weight": 1.0 - banded_w[SAFE_ASSET],
                    "est_vol": snap.est_portfolio_vol,
                }
            )
        elif cfg.enable_circuit_breaker and days_since_cb >= cfg.cb_cooldown_days:
            # Daily risk circuit breaker (checked strictly at close of `t`, executed at `t+1`)
            vix_val = float(vix_series.iloc[i]) if vix_series is not None and pd.notna(vix_series.iloc[i]) else 0.0
            vol_20d = (
                float(np.std(strat_rets[-20:], ddof=1) * np.sqrt(252.0))
                if len(strat_rets) >= 20
                else 0.0
            )
            dd_60d = 0.0
            if len(equity_hist) >= 60:
                eq_win = np.array(equity_hist[-60:], dtype=float)
                dd_60d = float(eq_win[-1] / eq_win.max() - 1.0)

            triggered = (
                vix_val >= cfg.cb_vix_trigger
                or vol_20d >= cfg.cb_vol_mult_trigger * cfg.target_annual_vol
                or dd_60d <= cfg.cb_drawdown_trigger
            )
            if triggered:
                def_idx = shy_i
                if cfg.defensive_bond_asset in px.columns and i >= 200:
                    bond_s = px[cfg.defensive_bond_asset].iloc[i - 199 : i + 1]
                    if float(bond_s.iloc[-1]) > float(bond_s.mean()):
                        def_idx = ief_i
                scaled = current_w.copy()
                freed = 0.0
                for j in range(len(FULL_UNIVERSE)):
                    if j != shy_i and j != ief_i:
                        cut = scaled[j] * (1.0 - cfg.cb_scale_factor)
                        scaled[j] -= cut
                        freed += cut
                scaled[def_idx] += freed
                pending_w = scaled / scaled.sum()
                cb_triggers += 1
                days_since_cb = 0

    ret_df = pd.DataFrame(
        {
            "AlphaEngine": strat_rets,
            "SPY_BuyHold": spy_rets,
            "Balanced_60_40": b6040_rets,
            "SHY_Cash": shy_rets,
        },
        index=pd.DatetimeIndex(eval_dates),
    )
    eq_df = (1.0 + ret_df).cumprod()
    weights_df = pd.DataFrame(weight_rows).set_index("date")
    regime_df = pd.DataFrame(regime_rows).set_index("date")

    rf = ret_df["SHY_Cash"]
    metrics = {
        col: compute_performance_metrics(ret_df[col], rf_returns=rf)
        for col in ("AlphaEngine", "SPY_BuyHold", "Balanced_60_40")
    }

    # Stress-regime performance windows
    stress_windows = {
        "2018_Q4_Selloff": ("2018-09-01", "2018-12-31"),
        "2020_COVID_Crash": ("2020-02-01", "2020-05-31"),
        "2022_Rate_Hike_Bear": ("2022-01-01", "2022-12-31"),
        "2023_2026_Modern_OOS": ("2023-01-01", str(ret_df.index[-1].date())),
    }
    stress_regimes: dict[str, dict[str, dict[str, float]]] = {}
    for label, (s_start, s_end) in stress_windows.items():
        sub = ret_df.loc[s_start:s_end]
        if len(sub) >= 10:
            sub_rf = sub["SHY_Cash"]
            stress_regimes[label] = {
                col: compute_performance_metrics(sub[col], rf_returns=sub_rf)
                for col in ("AlphaEngine", "SPY_BuyHold", "Balanced_60_40")
            }

    n_years = len(ret_df) / 252.0
    avg_annual_turnover = round(total_turnover / max(n_years, 1e-6), 3)

    return BacktestResult(
        daily_returns=ret_df,
        equity_curves=eq_df,
        weights_history=weights_df,
        regime_history=regime_df,
        metrics=metrics,
        stress_regimes=stress_regimes,
        last_snapshot=last_snap,
        final_weights=dict(zip(FULL_UNIVERSE, (pending_w if pending_w is not None else current_w).tolist())),
        avg_annual_turnover=avg_annual_turnover,
        total_tx_cost_pct=round(total_tx_cost, 4),
        circuit_breaker_triggers=cb_triggers,
    )


def run_robustness_grid(
    prices_wide: pd.DataFrame,
    macro_wide: pd.DataFrame | None = None,
    tx_cost_bps: float = 10.0,
) -> pd.DataFrame:
    """Verify edge is structural (not overfit to one parameter) across a small grid."""
    rows: list[dict[str, Any]] = []
    for top_k in (3, 4, 5):
        for target_vol in (0.12, 0.14, 0.16):
            cfg = StrategyConfig(top_k=top_k, target_annual_vol=target_vol, tx_cost_bps=tx_cost_bps)
            res = run_backtest(prices_wide, macro_wide, cfg=cfg)
            m = res.metrics["AlphaEngine"]
            rows.append(
                {
                    "top_k": top_k,
                    "target_vol": target_vol,
                    "cagr": m["cagr"],
                    "ann_vol": m["ann_vol"],
                    "sharpe": m["sharpe"],
                    "calmar": m["calmar"],
                    "max_drawdown": m["max_drawdown"],
                    "annual_turnover": res.avg_annual_turnover,
                }
            )
    return pd.DataFrame(rows)
