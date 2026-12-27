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

import numpy as np
import pandas as pd

from quant_engine.backtest import _month_end_trading_dates, compute_performance_metrics
from quant_engine.optimizer import ledoit_wolf_cov
from quant_engine.schemas import SAFE_ASSET
from quant_engine.sp500_edgar import load_sp500_fundamentals
from quant_engine.sp500_universe import load_sp500_constituents, load_sp500_prices_wide
from quant_engine.storage import load_macro_wide, load_prices_wide

OUTPUT_DIR = Path("output")


def _z_clip(s: pd.Series, clip: float = 3.0) -> pd.Series:
    std = float(s.std(ddof=1))
    if not np.isfinite(std) or std == 0.0:
        return pd.Series(0.0, index=s.index)
    return ((s - float(s.mean())) / std).clip(-clip, clip)


def _sector_z(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("sector")[col].transform(lambda g: _z_clip(g.fillna(g.median())))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    const_df = load_sp500_constituents()
    sector_map = dict(zip(const_df["ticker"], const_df["sector"]))
    px_wide = load_sp500_prices_wide()
    fund_df = load_sp500_fundamentals()
    etf_px = load_prices_wide()
    macro_wide = load_macro_wide()

    ret_63 = px_wide.pct_change(63)
    ret_126 = px_wide.pct_change(126)
    ret_252_ex21 = px_wide.shift(21) / px_wide.shift(252) - 1.0
    vol_63 = px_wide.pct_change().rolling(63).std() * np.sqrt(252.0)
    sma_200 = px_wide.rolling(200).mean()

    month_ends = sorted(_month_end_trading_dates(px_wide.index))
    # Start evaluation after 252 trading days warmup
    eval_months = [d for d in month_ends if px_wide.index.get_loc(d) >= 253]
    start_dt = eval_months[0]
    daily_dates = px_wide.index[px_wide.index >= start_dt]
    eval_month_set = set(eval_months)

    all_tickers = list(dict.fromkeys(list(px_wide.columns) + ["IEF", SAFE_ASSET]))
    comb_px = pd.concat([px_wide, etf_px[["IEF", SAFE_ASSET]]], axis=1, sort=False)
    comb_px = comb_px.loc[:, ~comb_px.columns.duplicated()].reindex(daily_dates).ffill()
    daily_rets = comb_px[all_tickers].pct_change().fillna(0.0)
    idx_map = {t: i for i, t in enumerate(all_tickers)}
    tx_rate = 10.0 / 10_000.0

    current_w = np.zeros(len(all_tickers), dtype=float)
    current_w[idx_map[SAFE_ASSET]] = 1.0
    pending_w: np.ndarray | None = None
    prev_sel: set[str] = set()
    out_rets: list[float] = []
    last_table: pd.DataFrame | None = None
    last_dt = eval_months[-1]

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

        if dt in eval_month_set:
            # Strictly point-in-time SEC EDGAR snapshot: filed_date <= dt
            elig_fund = fund_df[fund_df["filed_date"] <= dt]
            if elig_fund.empty:
                continue
            latest_f = (
                elig_fund.sort_values(["ticker", "filed_date", "period_end"])
                .groupby("ticker", as_index=False)
                .last()
                .set_index("ticker")
            )

            valid = ret_252_ex21.loc[dt].dropna().index.intersection(latest_f.index)
            if len(valid) < 30:
                continue

            blended = 0.25 * ret_63.loc[dt, valid] + 0.35 * ret_126.loc[dt, valid] + 0.40 * ret_252_ex21.loc[dt, valid]
            v63 = vol_63.loc[dt, valid].clip(lower=0.08)
            snap = pd.DataFrame(
                {
                    "ticker": valid,
                    "sector": [sector_map.get(t, "Unknown") for t in valid],
                    "mom_raw": (blended / v63).to_numpy(dtype=float),
                    "mom_12m": ret_252_ex21.loc[dt, valid].to_numpy(dtype=float),
                    "vol_63d": v63.to_numpy(dtype=float),
                    "above_sma_200": (px_wide.loc[dt, valid] > sma_200.loc[dt, valid]).to_numpy(dtype=bool),
                    "operating_margin": latest_f.loc[valid, "operating_margin"].to_numpy(dtype=float),
                    "roa": latest_f.loc[valid, "roa"].to_numpy(dtype=float),
                    "equity_ratio": latest_f.loc[valid, "equity_ratio"].to_numpy(dtype=float),
                    "ocf_to_assets": latest_f.loc[valid, "ocf_to_assets"].to_numpy(dtype=float),
                }
            )

            snap["momentum_z"] = _z_clip(snap["mom_raw"])
            q_parts = [
                _sector_z(snap, "operating_margin"),
                _sector_z(snap, "roa"),
                _sector_z(snap, "equity_ratio"),
            ]
            snap["sector_quality_z"] = pd.concat(q_parts, axis=1).mean(axis=1)
            snap["ocf_quality_z"] = _sector_z(snap, "ocf_to_assets")
            snap["low_vol_z"] = _z_clip(-snap["vol_63d"])
            snap["composite_score"] = (
                0.40 * snap["momentum_z"]
                + 0.30 * snap["sector_quality_z"]
                + 0.15 * snap["ocf_quality_z"]
                + 0.15 * snap["low_vol_z"]
            )

            passing = snap[snap["above_sma_200"] & (snap["vol_63d"] <= 0.65)].sort_values(
                "composite_score", ascending=False
            )
            ranked = passing["ticker"].tolist()
            sec_lookup = dict(zip(passing["ticker"], passing["sector"]))

            top_k, rank_buffer, max_per_sector = 15, 5, 3
            selected: list[str] = []
            sec_counts: dict[str, int] = {}

            def _can_add(t: str) -> bool:
                s = sec_lookup.get(t, "Unknown")
                return sec_counts.get(s, 0) < max_per_sector

            if prev_sel:
                for t in ranked[: top_k + rank_buffer]:
                    if t in prev_sel and len(selected) < top_k and _can_add(t):
                        selected.append(t)
                        s = sec_lookup.get(t, "Unknown")
                        sec_counts[s] = sec_counts.get(s, 0) + 1
            for t in ranked:
                if len(selected) >= top_k:
                    break
                if t not in selected and _can_add(t):
                    selected.append(t)
                    s = sec_lookup.get(t, "Unknown")
                    sec_counts[s] = sec_counts.get(s, 0) + 1
            prev_sel = set(selected)

            w_dict: dict[str, float] = {}
            if selected:
                vols = passing.set_index("ticker")["vol_63d"].reindex(selected).clip(lower=0.10)
                inv_v = 1.0 / vols
                inv_v = inv_v / inv_v.sum()
                breadth = len(selected) / float(top_k)
                w_dict = {t: float(min(inv_v[t] * breadth, 0.10)) for t in selected}

                cov_w = daily_rets[selected].loc[:dt].iloc[-63:]
                if len(cov_w) >= 20:
                    cov_mat = ledoit_wolf_cov(cov_w).to_numpy(dtype=float)
                    w_vec = np.array([w_dict[t] for t in selected], dtype=float)
                    est_vol = float(np.sqrt(max(float(w_vec @ cov_mat @ w_vec), 0.0)))
                    if est_vol > 0.15 and est_vol > 0:
                        scale = min(1.0, 0.15 / est_vol)
                        w_dict = {t: w * scale for t, w in w_dict.items()}

            if macro_wide is not None and not macro_wide.empty and "VIXCLS" in macro_wide.columns:
                ms = macro_wide["VIXCLS"].loc[:dt].dropna()
                if not ms.empty and float(ms.iloc[-1]) >= 30.0:
                    w_dict = {t: w * 0.65 for t, w in w_dict.items()}

            def_target = SAFE_ASSET
            ief_s = etf_px["IEF"].loc[:dt].dropna()
            shy_s = etf_px[SAFE_ASSET].loc[:dt].dropna()
            if len(ief_s) >= 200 and len(shy_s) >= 64:
                if float(ief_s.iloc[-1]) > float(ief_s.iloc[-200:].mean()):
                    if float(ief_s.iloc[-1] / ief_s.iloc[-64] - 1.0) > float(shy_s.iloc[-1] / shy_s.iloc[-64] - 1.0):
                        def_target = "IEF"
            rem = max(0.0, 1.0 - sum(w_dict.values()))
            w_dict[def_target] = w_dict.get(def_target, 0.0) + rem

            if dt == last_dt:
                sel_df = passing[passing["ticker"].isin(selected)].copy()
                sel_df["target_weight_pct"] = [round(w_dict.get(t, 0.0) * 100, 2) for t in sel_df["ticker"]]
                last_table = sel_df.sort_values("composite_score", ascending=False)

            pw = np.zeros(len(all_tickers), dtype=float)
            for t, w in w_dict.items():
                if t in idx_map:
                    pw[idx_map[t]] = w
            pending_w = pw

    strat_s = pd.Series(out_rets, index=daily_dates)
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
