"""Upgrade 3: 4-Factor Orthogonal Alpha + Purged Walk-Forward Ridge ML Ranker.

The universe on each date is the 20 largest S&P 500 companies in the index holdings known by then, so no stock is
chosen in hindsight. Computes 4 strictly point-in-time Z-scored factors:
  1. momentum_z (blended 3m/6m/12-1m risk-adjusted return)
  2. quality_z  (SEC EDGAR filed_date <= t: operating_margin, roa, equity_ratio)
  3. value_z    (mean-reversion value proxy: -1 * 252d cumulative return, since XBRL lacks mkt cap)
  4. low_vol_z  (-1 * realized 63d annual volatility)

Compares Equal-Weight 4-Factor Baseline vs Purged Walk-Forward Ridge(alpha=10.0) with a strict
21-trading-day embargo. The Iron Rule (OOS Sharpe) chose the baseline, which is now fixed. Generates
`output/v4_final_tearsheet.md` and `output/v4_final_equity_curve.png`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from quant_engine.backtest import BacktestResult, _month_end_trading_dates, compute_performance_metrics, run_backtest
from quant_engine.edgar_client import FUNDAMENTALS_BASIS_LINE, load_equity_prices_wide
from quant_engine.optimizer import hrp_weights
from quant_engine.phase_b import get_latest_fundamentals_as_of
from quant_engine.schemas import SAFE_ASSET, StrategyConfig
from quant_engine.sp500_history import V4_UNIVERSE_SIZE, load_largest_companies, load_v4_fundamentals, v4_universe_as_of
from quant_engine.storage import load_macro_wide, load_prices_wide

OUTPUT_DIR = Path("output")
ETF_SHARE, STOCK_SHARE = 0.60, 0.40
# Won the Iron Rule comparison. Both models are nearly tied, so picking the winner again on every run would swap the
# whole stock sleeve back and forth, at a cost that no backtest includes.
STOCK_MODEL = "EqualWeight_4Factor"
FACTOR_COLS = ("momentum_z", "quality_z", "value_z", "low_vol_z")
# Newly listed companies need a year of prices before they can be scored.
MIN_SCORED = 17
UNIVERSE_LINE = f"- **Stock Universe:** the `{V4_UNIVERSE_SIZE}` largest S&P 500 companies on each date (no survivorship bias)"


def _zscore_clip(series: pd.Series, clip: float = 3.0) -> pd.Series:
    std = float(series.std(ddof=1))
    if not np.isfinite(std) or std == 0.0:
        return pd.Series(0.0, index=series.index)
    return ((series - float(series.mean())) / std).clip(-clip, clip)


def compute_four_factors_as_of(
    eq_px: pd.DataFrame,
    fund_df: pd.DataFrame,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """Compute 4 strictly point-in-time cross-sectional Z-scored factors as of `as_of_date`."""
    ts = pd.Timestamp(as_of_date)
    px = eq_px.loc[:ts]
    daily_rets = px.pct_change().dropna(how="all")
    latest_fund = get_latest_fundamentals_as_of(fund_df, ts).set_index("ticker")

    rows: list[dict[str, Any]] = []
    for ticker in px.columns:
        if ticker not in latest_fund.index:
            continue
        s = px[ticker].dropna()
        if len(s) < 253:
            continue
        r63 = float(s.iloc[-1] / s.iloc[-64] - 1.0)
        r126 = float(s.iloc[-1] / s.iloc[-127] - 1.0)
        r252 = float(s.iloc[-1] / s.iloc[-253] - 1.0)
        r252_ex21 = float(s.iloc[-22] / s.iloc[-253] - 1.0)
        blended = 0.25 * r63 + 0.35 * r126 + 0.40 * r252_ex21

        rw = daily_rets[ticker].dropna().iloc[-63:]
        ann_vol = max(float(rw.std(ddof=1) * np.sqrt(252.0)) if len(rw) >= 20 else 0.25, 0.08)
        sma_200 = float(s.iloc[-200:].mean())

        f_row = latest_fund.loc[ticker]
        rows.append(
            {
                "ticker": ticker,
                "mom_raw": blended / ann_vol,
                "op_margin": f_row["operating_margin"],
                "roa": f_row["roa"],
                "eq_ratio": f_row["equity_ratio"],
                "val_raw": -r252,  # Mean-reversion value proxy (documented)
                "low_vol_raw": -ann_vol,
                "ann_vol": ann_vol,
                "above_trend": float(s.iloc[-1]) > sma_200,
            }
        )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index("ticker")
    df["momentum_z"] = _zscore_clip(df["mom_raw"])
    q_cols = [
        _zscore_clip(df[c].fillna(df[c].median()))
        for c in ("op_margin", "roa", "eq_ratio")
    ]
    df["quality_z"] = pd.concat(q_cols, axis=1).mean(axis=1)
    df["value_z"] = _zscore_clip(df["val_raw"])
    df["low_vol_z"] = _zscore_clip(df["low_vol_raw"])
    return df


def train_purged_walk_forward_ranker(
    panel_df: pd.DataFrame,
    test_date: pd.Timestamp,
    trading_dates: pd.DatetimeIndex,
    embargo_days: int = 21,
    min_train_months: int = 36,
    alpha: float = 10.0,
) -> Ridge | None:
    """Train Ridge(alpha) using strictly purged history with >= `embargo_days` trading-day gap."""
    test_pos = trading_dates.get_indexer([pd.Timestamp(test_date)], method="ffill")[0]
    cutoff_pos = test_pos - embargo_days
    if cutoff_pos < 0:
        return None
    cutoff_date = trading_dates[cutoff_pos]

    train = panel_df[panel_df["date"] <= cutoff_date]
    if train["date"].nunique() < min_train_months:
        return None

    X = train[list(FACTOR_COLS)].to_numpy(dtype=float)
    y = train["fwd_21d_vol_adj_rank"].to_numpy(dtype=float)
    model = Ridge(alpha=alpha)
    model.fit(X, y)
    return model


def _run_stock_sleeve(
    mode: str,
    panel_df: pd.DataFrame,
    eq_px: pd.DataFrame,
    etf_px: pd.DataFrame,
    macro_wide: pd.DataFrame | None,
    eval_dates: pd.DatetimeIndex,
    trading_dates: pd.DatetimeIndex,
    top_k: int = 6,
    rank_buffer: int = 2,
    tx_cost_bps: float = 10.0,
) -> tuple[pd.Series, dict[str, float]]:
    """Daily returns, and the weights held from the last close on."""
    tickers = list(eq_px.columns)
    all_tickers = tickers + ["IEF", SAFE_ASSET]
    combined_px = pd.concat([eq_px, etf_px[["IEF", SAFE_ASSET]]], axis=1).reindex(etf_px.index).ffill()
    daily_rets = combined_px[all_tickers].pct_change().fillna(0.0)
    month_ends = _month_end_trading_dates(etf_px.index, complete_only=True)
    tx_rate = tx_cost_bps / 10_000.0

    current_w = np.zeros(len(all_tickers), dtype=float)
    current_w[all_tickers.index(SAFE_ASSET)] = 1.0
    pending_w: np.ndarray | None = None
    prev_sel: set[str] = set()
    rets_out: list[float] = []

    for dt in eval_dates:
        r_vec = daily_rets.loc[dt].to_numpy(dtype=float)
        tx_cost = 0.0
        if pending_w is not None:
            tx_cost = float(np.abs(pending_w - current_w).sum()) * tx_rate
            current_w = pending_w.copy()
            pending_w = None
        rets_out.append(float(np.dot(current_w, r_vec)) - tx_cost)

        grown = current_w * (1.0 + r_vec)
        if grown.sum() > 0:
            current_w = grown / grown.sum()

        if dt in month_ends:
            snap = panel_df[panel_df["date"] == dt].set_index("ticker")
            if snap.empty:
                continue
            if mode == "equal_weight":
                scores = snap[list(FACTOR_COLS)].mean(axis=1)
            else:
                model = train_purged_walk_forward_ranker(panel_df, dt, trading_dates)
                if model is None:
                    scores = snap[list(FACTOR_COLS)].mean(axis=1)
                else:
                    preds = model.predict(snap[list(FACTOR_COLS)].to_numpy(dtype=float))
                    scores = pd.Series(preds, index=snap.index)

            passing = [t for t in scores.index if bool(snap.loc[t, "above_trend"])]
            ranked = sorted(passing, key=lambda t: float(scores[t]), reverse=True)

            selected: list[str] = []
            if prev_sel:
                for t in ranked[: top_k + rank_buffer]:
                    if t in prev_sel and len(selected) < top_k:
                        selected.append(t)
            for t in ranked:
                if len(selected) >= top_k:
                    break
                if t not in selected:
                    selected.append(t)
            prev_sel = set(selected)

            w_dict: dict[str, float] = {}
            if selected:
                rw = daily_rets[selected].loc[:dt].iloc[-63:]
                hrp = hrp_weights(rw) if len(rw) >= 15 else {t: 1.0 / len(selected) for t in selected}
                breadth = len(selected) / float(top_k)
                w_dict = {t: min(hrp[t] * breadth, 0.25) for t in selected}

            # VIX stress brake
            if macro_wide is not None and not macro_wide.empty and "VIXCLS" in macro_wide.columns:
                ms = macro_wide["VIXCLS"].loc[:dt].dropna()
                if not ms.empty and float(ms.iloc[-1]) >= 30.0:
                    w_dict = {t: w * 0.65 for t, w in w_dict.items()}

            # Dynamic IEF/SHY safe harbor
            def_target = SAFE_ASSET
            ief_s = etf_px["IEF"].loc[:dt].dropna()
            shy_s = etf_px[SAFE_ASSET].loc[:dt].dropna()
            if len(ief_s) >= 200 and len(shy_s) >= 64:
                if float(ief_s.iloc[-1]) > float(ief_s.iloc[-200:].mean()):
                    if float(ief_s.iloc[-1] / ief_s.iloc[-64] - 1.0) > float(shy_s.iloc[-1] / shy_s.iloc[-64] - 1.0):
                        def_target = "IEF"

            rem = max(0.0, 1.0 - sum(w_dict.values()))
            w_dict[def_target] = w_dict.get(def_target, 0.0) + rem
            pending_w = np.array([w_dict.get(t, 0.0) for t in all_tickers], dtype=float)

    final_w = pending_w if pending_w is not None else current_w
    return pd.Series(rets_out, index=eval_dates), dict(zip(all_tickers, final_w.tolist()))


@dataclass(frozen=True)
class V4Run:
    """The V4 backtest and the portfolio it holds now. Paper orders use the same run, so they cannot differ from it."""

    etf: BacktestResult
    returns: pd.DataFrame
    metrics: dict[str, dict[str, float]]
    stock_weights: dict[str, float]

    @property
    def as_of(self) -> pd.Timestamp:
        return self.returns.index[-1]

    @property
    def last_signal(self) -> pd.Timestamp:
        return self.etf.last_snapshot.as_of_date

    @property
    def target_weights(self) -> dict[str, float]:
        """Combined portfolio from the last close on."""
        out: dict[str, float] = {}
        for share, sleeve in ((ETF_SHARE, self.etf.final_weights), (STOCK_SHARE, self.stock_weights)):
            for ticker, w in sleeve.items():
                out[ticker] = out.get(ticker, 0.0) + share * w
        return out


def run_v4() -> V4Run:
    """Run both sleeves on the stored data."""
    etf_px = load_prices_wide()
    eq_px = load_equity_prices_wide()
    fund_df = load_v4_fundamentals()
    largest = load_largest_companies()
    macro_wide = load_macro_wide()
    if eq_px.index[-1] != etf_px.index[-1]:
        raise RuntimeError(
            f"Stock prices end on {eq_px.index[-1].date()} and ETF prices on {etf_px.index[-1].date()}; refresh the market data."
        )

    res_v4 = run_backtest(etf_px, macro_wide, cfg=StrategyConfig())
    eval_dates = res_v4.daily_returns.index
    trading_dates = eq_px.index
    month_ends = sorted(_month_end_trading_dates(trading_dates, complete_only=True))

    # Build monthly factor panel + 21-day forward vol-adjusted cross-sectional rank label
    panel_rows: list[pd.DataFrame] = []
    for dt in month_ends:
        if dt < eval_dates[0] - pd.Timedelta(days=400):
            continue
        universe = v4_universe_as_of(largest, dt)
        f_df = compute_four_factors_as_of(eq_px[eq_px.columns.intersection(universe)], fund_df, dt)
        if f_df.empty:
            continue
        pos = trading_dates.get_loc(dt)
        if pos + 21 < len(trading_dates):
            fwd_dt = trading_dates[pos + 21]
            fwd_ret = (eq_px.loc[fwd_dt, f_df.index] / eq_px.loc[dt, f_df.index]) - 1.0
            fwd_vol_adj = fwd_ret / f_df["ann_vol"]
            f_df["fwd_21d_vol_adj_rank"] = fwd_vol_adj.rank(pct=True) - 0.5
        else:
            f_df["fwd_21d_vol_adj_rank"] = np.nan
        f_df["date"] = dt
        f_df["ticker"] = f_df.index
        panel_rows.append(f_df.reset_index(drop=True))

    panel_df = pd.concat(panel_rows, ignore_index=True)
    scored = panel_df[panel_df["date"] >= eval_dates[0]].groupby("date").size()
    if scored.min() < MIN_SCORED:
        raise RuntimeError(f"Only {scored.min()} of {V4_UNIVERSE_SIZE} V4 stocks have data in some month; refresh the inputs.")

    eq_4f, stock_weights = _run_stock_sleeve("equal_weight", panel_df, eq_px, etf_px, macro_wide, eval_dates, trading_dates)
    ml_4f, _ = _run_stock_sleeve("ridge_ml", panel_df, eq_px, etf_px, macro_wide, eval_dates, trading_dates)

    rf = res_v4.daily_returns["SHY_Cash"]
    comb_v4 = ETF_SHARE * res_v4.daily_returns["AlphaEngine"] + STOCK_SHARE * eq_4f
    ret_df = pd.DataFrame(
        {
            "V4_Combined_60_40": comb_v4,
            "V4_ETF_Engine": res_v4.daily_returns["AlphaEngine"],
            STOCK_MODEL: eq_4f,
            "Purged_Ridge_ML": ml_4f,
            "SPY_BuyHold": res_v4.daily_returns["SPY_BuyHold"],
            "Balanced_60_40": res_v4.daily_returns["Balanced_60_40"],
        }
    )
    metrics = {c: compute_performance_metrics(ret_df[c], rf_returns=rf) for c in ret_df.columns}
    return V4Run(res_v4, ret_df, metrics, stock_weights)


def write_portfolio(run: V4Run) -> None:
    """Current V4 portfolio for the dashboard: what the paper orders aim for."""
    rows = [
        {
            "Ticker": ticker,
            "ETF_Engine_pct": round(run.etf.final_weights.get(ticker, 0.0) * 100, 2),
            "Stock_Sleeve_pct": round(run.stock_weights.get(ticker, 0.0) * 100, 2),
            "Target_Weight_pct": round(w * 100, 2),
        }
        for ticker, w in sorted(run.target_weights.items(), key=lambda x: -x[1])
        if w > 1e-4
    ]
    data = {"as_of": str(run.as_of.date()), "last_signal": str(run.last_signal.date()), "weights": rows}
    (OUTPUT_DIR / "v4_portfolio.json").write_text(json.dumps(data, indent=2) + "\n")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run = run_v4()
    write_portfolio(run)
    ret_df, metrics, eval_dates = run.returns, run.metrics, run.returns.index

    # Equity curve chart
    eq_curves = (1.0 + ret_df).cumprod()
    fig, ax = plt.subplots(figsize=(11, 6))
    for col in ret_df.columns:
        ax.plot(eq_curves.index, eq_curves[col], label=col, linewidth=2.2 if col == "V4_Combined_60_40" else 1.3)
    ax.set_title("Quant Alpha Engine V4 Final Equity Curves (Net of 10 bps/side)")
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "v4_final_equity_curve.png", dpi=140)
    plt.close(fig)

    lines = [
        "# Quant Alpha Engine V4 — Final Institutional Tearsheet",
        "",
        f"- **Evaluation Window:** `{eval_dates[0].date()}` to `{eval_dates[-1].date()}`",
        f"- **Stock Sleeve Model:** `{STOCK_MODEL}`, fixed. Sharpe `{metrics[STOCK_MODEL]['sharpe']:.2f}` vs "
        f"`{metrics['Purged_Ridge_ML']['sharpe']:.2f}` for `Purged_Ridge_ML`",
        f"- **Portfolio Now:** last monthly signal `{run.last_signal.date()}`, see `v4_portfolio.json`",
        f"- **V4 ETF Circuit Breaker Triggers:** `{run.etf.circuit_breaker_triggers}`",
        UNIVERSE_LINE,
        FUNDAMENTALS_BASIS_LINE,
        "",
        "| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for col in ret_df.columns:
        m = metrics[col]
        lines.append(
            f"| **{col}** | {m['cagr']*100:.2f}% | {m['ann_vol']*100:.2f}% | "
            f"{m['sharpe']:.2f} | {m['calmar']:.2f} | {m['max_drawdown']*100:.2f}% |"
        )
    lines.extend(["", "![V4 Final Equity Curve](v4_final_equity_curve.png)"])
    report = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "v4_final_tearsheet.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
