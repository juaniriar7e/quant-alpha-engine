"""V5 Scale-Up: 12-Feature Cross-Sectional Engine + Purged Walk-Forward LightGBM Ranker.

Builds a strictly point-in-time monthly cross-sectional panel across the 500+ stock universe
(S&P 500 + Global ADRs), rank-normalizes all 12 features within each month-end `t`, trains a
Purged Walk-Forward LGBMRegressor (re-fit every 6 months, strictly purged `train_month <= t - 1m`),
and compares `SP500_LightGBM_Purged` vs `SP500_Simple_Momentum` vs `SPY_BuyHold`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant_engine.backtest import _month_end_trading_dates, compute_performance_metrics
from quant_engine.optimizer import ledoit_wolf_cov
from quant_engine.schemas import SAFE_ASSET
from quant_engine.sp500_universe import load_sp500_constituents, load_sp500_prices_wide
from quant_engine.storage import load_macro_wide, load_prices_wide

OUTPUT_DIR = Path("output")

FEATURES: tuple[str, ...] = (
    "ret_21d",
    "ret_63d",
    "ret_126d",
    "ret_252_ex_21d",
    "vol_21d",
    "vol_63d",
    "vol_ratio_21_63",
    "max_dd_63d",
    "dist_sma_50",
    "dist_sma_200",
    "pct_from_52w_high",
    "sector_rel_mom_126d",
)


def build_monthly_panel(px_wide: pd.DataFrame, sector_map: dict[str, str]) -> pd.DataFrame:
    """Compute 12 strictly point-in-time features + forward 21d vol-adjusted return rank."""
    daily_rets = px_wide.pct_change()
    trading_dates = px_wide.index
    month_ends = sorted(_month_end_trading_dates(trading_dates))

    # Precompute vectorized rolling metrics for speed across 500+ tickers
    ret_21 = px_wide.pct_change(21)
    ret_63 = px_wide.pct_change(63)
    ret_126 = px_wide.pct_change(126)
    ret_252_ex21 = px_wide.shift(21) / px_wide.shift(252) - 1.0

    vol_21 = daily_rets.rolling(21).std() * np.sqrt(252.0)
    vol_63 = daily_rets.rolling(63).std() * np.sqrt(252.0)
    vol_ratio = vol_21 / vol_63.replace(0.0, np.nan)

    roll_max_63 = px_wide.rolling(63).max()
    max_dd_63 = (px_wide / roll_max_63 - 1.0).rolling(63).min()

    sma_50 = px_wide.rolling(50).mean()
    sma_200 = px_wide.rolling(200).mean()
    dist_sma_50 = px_wide / sma_50 - 1.0
    dist_sma_200 = px_wide / sma_200 - 1.0

    roll_max_252 = px_wide.rolling(252).max()
    pct_52w = px_wide / roll_max_252 - 1.0

    # Forward 21-trading-day return (for TRAINING LABELS ONLY, strictly purged!)
    fwd_21 = px_wide.shift(-21) / px_wide - 1.0

    panel_parts: list[pd.DataFrame] = []
    for dt in month_ends:
        r252 = ret_252_ex21.loc[dt]
        valid = r252.dropna().index
        if len(valid) < 50:
            continue

        snap = pd.DataFrame(
            {
                "ticker": valid,
                "date": dt,
                "sector": [sector_map.get(t, "Unknown") for t in valid],
                "ret_21d": ret_21.loc[dt, valid].to_numpy(dtype=float),
                "ret_63d": ret_63.loc[dt, valid].to_numpy(dtype=float),
                "ret_126d": ret_126.loc[dt, valid].to_numpy(dtype=float),
                "ret_252_ex_21d": r252.loc[valid].to_numpy(dtype=float),
                "vol_21d": vol_21.loc[dt, valid].to_numpy(dtype=float),
                "vol_63d": vol_63.loc[dt, valid].to_numpy(dtype=float),
                "vol_ratio_21_63": vol_ratio.loc[dt, valid].to_numpy(dtype=float),
                "max_dd_63d": max_dd_63.loc[dt, valid].to_numpy(dtype=float),
                "dist_sma_50": dist_sma_50.loc[dt, valid].to_numpy(dtype=float),
                "dist_sma_200": dist_sma_200.loc[dt, valid].to_numpy(dtype=float),
                "pct_from_52w_high": pct_52w.loc[dt, valid].to_numpy(dtype=float),
                "above_sma_200": (px_wide.loc[dt, valid] > sma_200.loc[dt, valid]).to_numpy(dtype=bool),
                "raw_mom_12m": r252.loc[valid].to_numpy(dtype=float),
                "raw_vol_63d": vol_63.loc[dt, valid].to_numpy(dtype=float),
                "fwd_21d": fwd_21.loc[dt, valid].to_numpy(dtype=float),
            }
        )

        # Sector-relative 126d momentum (strictly cross-sectional at date dt)
        sec_med = snap.groupby("sector")["ret_126d"].transform("median")
        snap["sector_rel_mom_126d"] = snap["ret_126d"] - sec_med

        # Cross-sectionally rank-normalize all 12 features into [0, 1] strictly within date dt
        for col in FEATURES:
            snap[col] = snap[col].rank(pct=True)

        # Forward target: vol-adjusted 21d return rank (for training only)
        vol_adj = snap["fwd_21d"] / snap["raw_vol_63d"].clip(lower=0.10)
        snap["target_rank"] = vol_adj.rank(pct=True)
        panel_parts.append(snap)

    return pd.concat(panel_parts, ignore_index=True)


def _backtest_picks(
    score_col: str,
    pred_panel: pd.DataFrame,
    px_wide: pd.DataFrame,
    etf_px: pd.DataFrame,
    macro_wide: pd.DataFrame | None,
    top_k: int = 15,
    rank_buffer: int = 5,
    max_single_w: float = 0.10,
    max_vol_filter: float = 0.65,
    max_per_sector: int = 3,
    target_annual_vol: float = 0.15,
    vix_stress_threshold: float = 30.0,
    vix_stress_scale: float = 0.65,
    tx_cost_bps: float = 10.0,
) -> tuple[pd.Series, dict[str, float]]:
    eval_dates_m = sorted(pred_panel["date"].unique())
    start_dt = pd.Timestamp(eval_dates_m[0])
    daily_dates = px_wide.index[px_wide.index >= start_dt]
    month_end_set = set(pd.Timestamp(d) for d in eval_dates_m)

    all_tickers = list(dict.fromkeys(list(px_wide.columns) + ["IEF", SAFE_ASSET]))
    comb_px = pd.concat([px_wide, etf_px[["IEF", SAFE_ASSET]]], axis=1, sort=False)
    comb_px = comb_px.loc[:, ~comb_px.columns.duplicated()].reindex(daily_dates).ffill()
    daily_rets = comb_px[all_tickers].pct_change().fillna(0.0)
    idx_map = {t: i for i, t in enumerate(all_tickers)}
    tx_rate = tx_cost_bps / 10_000.0

    current_w = np.zeros(len(all_tickers), dtype=float)
    current_w[idx_map[SAFE_ASSET]] = 1.0
    pending_w: np.ndarray | None = None
    prev_sel: set[str] = set()
    last_weights: dict[str, float] = {}
    out_rets: list[float] = []

    for dt in daily_dates:
        r_vec = daily_rets.loc[dt].to_numpy(dtype=float)
        tx_cost = 0.0
        if pending_w is not None:
            tx_cost = float(np.abs(pending_w - current_w).sum()) * tx_rate
            current_w = pending_w.copy()
            pending_w = None
        out_rets.append(float(np.dot(current_w, r_vec)) - tx_cost)

        grown = current_w * (1.0 + r_vec)
        if grown.sum() > 0:
            current_w = grown / grown.sum()

        if dt in month_end_set:
            snap = pred_panel[pred_panel["date"] == dt]
            # 1. Structural trend + extreme-volatility exclusion (no lottery tickets > 65% vol)
            passing = snap[
                snap["above_sma_200"]
                & snap[score_col].notna()
                & (snap["raw_vol_63d"] <= max_vol_filter)
            ].sort_values(score_col, ascending=False)

            ranked = passing["ticker"].tolist()
            sec_lookup = dict(zip(passing["ticker"], passing["sector"]))

            # 2. Hysteresis buffer + sector concentration cap (max_per_sector=3)
            selected: list[str] = []
            sec_counts: dict[str, int] = {}

            def _can_add(t: str) -> bool:
                sec = sec_lookup.get(t, "Unknown")
                return sec_counts.get(sec, 0) < max_per_sector

            if prev_sel:
                for t in ranked[: top_k + rank_buffer]:
                    if t in prev_sel and len(selected) < top_k and _can_add(t):
                        selected.append(t)
                        sec = sec_lookup.get(t, "Unknown")
                        sec_counts[sec] = sec_counts.get(sec, 0) + 1
            for t in ranked:
                if len(selected) >= top_k:
                    break
                if t not in selected and _can_add(t):
                    selected.append(t)
                    sec = sec_lookup.get(t, "Unknown")
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
            prev_sel = set(selected)

            w_dict: dict[str, float] = {}
            if selected:
                vols = passing.set_index("ticker")["raw_vol_63d"].reindex(selected).clip(lower=0.10)
                inv_v = 1.0 / vols
                inv_v = inv_v / inv_v.sum()
                breadth = len(selected) / float(top_k)
                w_dict = {t: float(min(inv_v[t] * breadth, max_single_w)) for t in selected}

                # 3. Portfolio-level Ledoit-Wolf covariance vol targeting (unlevered <= 1.0)
                cov_w = daily_rets[selected].loc[:dt].iloc[-63:]
                if len(cov_w) >= 20:
                    cov_mat = ledoit_wolf_cov(cov_w).to_numpy(dtype=float)
                    w_vec = np.array([w_dict[t] for t in selected], dtype=float)
                    est_vol = float(np.sqrt(max(float(w_vec @ cov_mat @ w_vec), 0.0)))
                    if est_vol > target_annual_vol and est_vol > 0:
                        scale = min(1.0, target_annual_vol / est_vol)
                        w_dict = {t: w * scale for t, w in w_dict.items()}

            # 4. FRED VIX stress brake
            if macro_wide is not None and not macro_wide.empty and "VIXCLS" in macro_wide.columns:
                ms = macro_wide["VIXCLS"].loc[:dt].dropna()
                if not ms.empty and float(ms.iloc[-1]) >= vix_stress_threshold:
                    w_dict = {t: w * vix_stress_scale for t, w in w_dict.items()}

            # 5. Dynamic IEF/SHY defensive parking
            def_target = SAFE_ASSET
            ief_s = etf_px["IEF"].loc[:dt].dropna()
            shy_s = etf_px[SAFE_ASSET].loc[:dt].dropna()
            if len(ief_s) >= 200 and len(shy_s) >= 64:
                if float(ief_s.iloc[-1]) > float(ief_s.iloc[-200:].mean()):
                    if float(ief_s.iloc[-1] / ief_s.iloc[-64] - 1.0) > float(shy_s.iloc[-1] / shy_s.iloc[-64] - 1.0):
                        def_target = "IEF"
            rem = max(0.0, 1.0 - sum(w_dict.values()))
            w_dict[def_target] = w_dict.get(def_target, 0.0) + rem
            last_weights = w_dict

            pw = np.zeros(len(all_tickers), dtype=float)
            for t, w in w_dict.items():
                if t in idx_map:
                    pw[idx_map[t]] = w
            pending_w = pw

    return pd.Series(out_rets, index=daily_dates), last_weights


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    const_df = load_sp500_constituents()
    sector_map = dict(zip(const_df["ticker"], const_df["sector"]))
    px_wide = load_sp500_prices_wide()
    etf_px = load_prices_wide()
    macro_wide = load_macro_wide()

    print(f"[V5-ML] Building monthly 12-feature panel across {px_wide.shape[1]} tickers...")
    panel = build_monthly_panel(px_wide, sector_map)
    all_months = sorted(panel["date"].unique())
    print(f"[V5-ML] Panel built: {len(panel):,} stock-month rows across {len(all_months)} months.")

    # Purged Walk-Forward LightGBM Tuned (Huber loss, strong regularization, re-fit every 6 months)
    feat_list = list(FEATURES)
    pred_chunks: list[pd.DataFrame] = []
    imp_acc = np.zeros(len(feat_list), dtype=float)
    n_fits = 0
    model: lgb.LGBMRegressor | None = None

    for i in range(36, len(all_months)):
        test_dt = all_months[i]
        if model is None or (i - 36) % 6 == 0:
            purge_dt = all_months[i - 2]  # Strictly 1 full month gap so fwd_21d cannot overlap test_dt!
            train = panel[(panel["date"] <= purge_dt) & panel["target_rank"].notna()]
            model = lgb.LGBMRegressor(
                objective="huber",
                n_estimators=100,
                max_depth=3,
                num_leaves=7,
                learning_rate=0.03,
                reg_alpha=1.0,
                reg_lambda=5.0,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=100,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(train[feat_list].to_numpy(dtype=float), train["target_rank"].to_numpy(dtype=float))
            imp_acc += model.feature_importances_
            n_fits += 1

        test = panel[panel["date"] == test_dt].copy()
        test["lgb_score"] = model.predict(test[feat_list].to_numpy(dtype=float))
        # Structural risk-controlled alpha: sector-leading low-vol compounders
        r_adj = (test["raw_mom_12m"] / test["raw_vol_63d"].clip(lower=0.10)).rank(pct=True)
        r_lowvol = (-test["raw_vol_63d"]).rank(pct=True)
        test["rc_alpha"] = 0.60 * r_adj + 0.25 * r_lowvol + 0.15 * test["sector_rel_mom_126d"]
        pred_chunks.append(test)

    pred_panel = pd.concat(pred_chunks, ignore_index=True)

    rc_rets, last_rc_w = _backtest_picks("rc_alpha", pred_panel, px_wide, etf_px, macro_wide)
    lgb_rets, last_lgb_w = _backtest_picks("lgb_score", pred_panel, px_wide, etf_px, macro_wide)

    spy_rets = etf_px["SPY"].pct_change().reindex(lgb_rets.index).fillna(0.0)
    rf_rets = etf_px[SAFE_ASSET].pct_change().reindex(lgb_rets.index).fillna(0.0)

    ret_df = pd.DataFrame(
        {
            "SP500_RiskControlled_Alpha": rc_rets,
            "SP500_LightGBM_Tuned": lgb_rets,
            "SPY_BuyHold": spy_rets,
        }
    )
    metrics = {c: compute_performance_metrics(ret_df[c], rf_returns=rf_rets) for c in ret_df.columns}

    # Equity curve chart
    eq = (1.0 + ret_df).cumprod()
    fig, ax = plt.subplots(figsize=(11, 6))
    for c in ret_df.columns:
        ax.plot(eq.index, eq[c], label=c, linewidth=2.0 if "RiskControlled" in c else 1.4)
    ax.set_title("V5 Tuned S&P 500 + Global ADRs: Structural Risk-Controlled Alpha vs LightGBM vs SPY")
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "v5_sp500_equity_curve.png", dpi=140)
    plt.close(fig)

    # Top 15 latest stock opportunities CSV (from active selected RiskControlled Alpha portfolio, diversified)
    last_dt = pred_panel["date"].max()
    last_snap = pred_panel[
        (pred_panel["date"] == last_dt)
        & pred_panel["above_sma_200"]
        & (pred_panel["raw_vol_63d"] <= 0.65)
    ].copy()
    last_snap = last_snap.sort_values("rc_alpha", ascending=False)
    sel_rows = []
    sec_c: dict[str, int] = {}
    for _, row in last_snap.iterrows():
        if len(sel_rows) >= 15:
            break
        sec = row["sector"]
        if sec_c.get(sec, 0) < 3:
            sel_rows.append(row)
            sec_c[sec] = sec_c.get(sec, 0) + 1
    top15_df = pd.DataFrame(sel_rows)
    top15 = pd.DataFrame(
        {
            "Ticker": top15_df["ticker"],
            "Sector": top15_df["sector"],
            "RC_Alpha_Score": top15_df["rc_alpha"].round(4),
            "LightGBM_Score": top15_df["lgb_score"].round(4),
            "Mom_12m_ex1m": (top15_df["raw_mom_12m"] * 100).round(2),
            "Vol_63d_pct": (top15_df["raw_vol_63d"] * 100).round(2),
            "Target_Weight_pct": [round(last_rc_w.get(t, 0.0) * 100, 2) for t in top15_df["ticker"]],
        }
    )
    top15.to_csv(OUTPUT_DIR / "v5_sp500_top_picks.csv", index=False)

    # Feature importances
    avg_imp = imp_acc / max(n_fits, 1)
    imp_df = pd.DataFrame({"feature": feat_list, "importance": avg_imp}).sort_values("importance", ascending=False)

    lines = [
        "# V5 Scale-Up Tearsheet — S&P 500 + Global ADRs (Purged Walk-Forward LightGBM)",
        "",
        f"- **Universe Size:** `{px_wide.shape[1]}` stocks | **Panel Rows:** `{len(panel):,}` stock-months",
        f"- **OOS Evaluation Window:** `{ret_df.index[0].date()}` to `{ret_df.index[-1].date()}`",
        f"- **Model Refits:** `{n_fits}` (expanding window, strict 1-month purge, 10 bps/side tx cost)",
        "",
        "| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in ret_df.columns:
        m = metrics[c]
        lines.append(
            f"| **{c}** | {m['cagr']*100:.2f}% | {m['ann_vol']*100:.2f}% | "
            f"{m['sharpe']:.2f} | {m['calmar']:.2f} | {m['max_drawdown']*100:.2f}% |"
        )
    lines.extend(
        [
            "",
            "> **Survivorship Bias Note:** This S&P 500 + Global ADR backtest uses current index constituents back to 2016, "
            "which introduces upward survivorship bias. Treat relative alpha (LightGBM vs Simple Momentum on the same universe) "
            "as the primary signal validation.",
            "",
            "## Feature Importances (Avg. Across Walk-Forward Refits)",
            "",
            "| Feature | Avg Importance |",
            "| :--- | :---: |",
        ]
    )
    for _, row in imp_df.iterrows():
        lines.append(f"| `{row['feature']}` | {row['importance']:.1f} |")

    lines.extend(
        [
            "",
            f"## Top 15 Opportunities (As of {last_dt.date()})",
            "",
            "| Ticker | Sector | LightGBM Score | 12m Mom (%) | 63d Vol (%) | Target Wt (%) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, r in top15.iterrows():
        lines.append(
            f"| **{r['Ticker']}** | {r['Sector']} | {r['LightGBM_Score']:.4f} | "
            f"{r['Mom_12m_ex1m']:.2f}% | {r['Vol_63d_pct']:.2f}% | {r['Target_Weight_pct']:.2f}% |"
        )
    lines.extend(["", "![V5 S&P 500 ML Equity Curve](v5_sp500_equity_curve.png)"])

    report = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "v5_sp500_ml_tearsheet.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
