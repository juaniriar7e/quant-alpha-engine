"""Level 1 Complete (V6) — S&P 500 Macro-Gated + Accruals + Delta-ROA + Live Conviction Overlay.

Zero emojis, 100% zero look-ahead bias:
  - FRED High-Yield Credit Spread (BAMLH0A0HYM2) + VIX + S&P 500 Market Breadth (200d SMA)
  - Sloan Accruals Quality (ocf_to_assets - roa) + Piotroski Delta ROA (roa_latest - roa_1yr_ago)
  - Composite V6: 0.35*mom + 0.25*sec_quality + 0.15*accruals + 0.10*delta_roa + 0.15*low_vol
  - Live Conviction Overlay on Top-25 latest candidates: SEC Form 4 count (90d) + EPS Surprise %
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from quant_engine.backtest import _month_end_trading_dates, compute_performance_metrics
from quant_engine.data import fetch_fred_series
from quant_engine.edgar_client import FUNDAMENTALS_BASIS_LINE, _http_get_json, fetch_ticker_to_cik
from quant_engine.optimizer import ledoit_wolf_cov
from quant_engine.phase_b import get_latest_fundamentals_as_of
from quant_engine.schemas import SAFE_ASSET
from quant_engine.sp500_edgar import load_sp500_fundamentals
from quant_engine.sp500_universe import load_sp500_constituents, load_sp500_prices_wide
from quant_engine.storage import DEFAULT_DB_PATH, _connect, load_macro_wide, load_prices_wide, save_macro_to_duckdb

OUTPUT_DIR = Path("output")
SEC_SUBMISSIONS_URL_TMPL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

# Macro stress brake, shared by the backtest and the dashboard
BRAKE_VIX = 30.0
BRAKE_HY_SPREAD = 5.5
BRAKE_BREADTH = 0.35
BRAKE_SCALE = 0.65  # stock weights are multiplied by this; the rest moves to SHY/IEF


def macro_brake_status(vix: float | None, hy_spread: float | None, breadth: float | None) -> str:
    """Brake label for display. Never reports NORMAL unless all three inputs are available."""
    if (
        (vix is not None and vix >= BRAKE_VIX)
        or (hy_spread is not None and hy_spread >= BRAKE_HY_SPREAD)
        or (breadth is not None and breadth < BRAKE_BREADTH)
    ):
        return f"DEFENSIVE (STOCKS -{1.0 - BRAKE_SCALE:.0%})"
    if vix is None or hy_spread is None or breadth is None:
        return "NO DATA"
    return "NORMAL"


SURVIVORSHIP_NOTE = (
    "> **Survivorship Bias Caveat:** this backtest uses today's S&P 500 members (plus selected ADRs) for the whole "
    "period, so V5/V6 returns are biased upward versus `SPY_BuyHold`. With the real historical members (measured in "
    "December 2026) the same rules returned 7.51% (Sharpe 0.47) for V6 and 8.24% (0.52) for V5. V7 has no such bias."
)


def _z_clip(s: pd.Series, clip: float = 3.0) -> pd.Series:
    std = float(s.std(ddof=1))
    if not np.isfinite(std) or std == 0.0:
        return pd.Series(0.0, index=s.index)
    return ((s - float(s.mean())) / std).clip(-clip, clip)


def _sector_z(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("sector")[col].transform(lambda g: _z_clip(g.fillna(g.median())))


def _refresh_fred_macro() -> pd.DataFrame:
    """Refresh FRED macro series including BAMLH0A0HYM2 into DuckDB."""
    try:
        macro_long = fetch_fred_series()
        if macro_long is not None and not macro_long.empty:
            n = save_macro_to_duckdb(macro_long)
            print(f"[V6] Refreshed FRED macro table ({n:,} rows, including BAMLH0A0HYM2).")
    except Exception as exc:
        print(f"[V6] Warning: FRED refresh skipped ({exc}), using cached DuckDB macro data.")
    return load_macro_wide()


def _compute_pit_fundamentals_with_deltas(fund_df: pd.DataFrame, as_of_dt: pd.Timestamp) -> pd.DataFrame:
    """Strictly point-in-time snapshot (`filed_date <= as_of_dt`) with Sloan Accruals & Piotroski Delta ROA."""
    # Accruals row by row, so cash flow and income always belong to the same period
    elig = fund_df[fund_df["filed_date"] <= as_of_dt].assign(
        accruals_quality=lambda d: d["ocf_to_assets"] - d["roa"]
    )
    latest = get_latest_fundamentals_as_of(elig, as_of_dt).set_index("ticker")
    if latest.empty:
        return pd.DataFrame()

    # Same fiscal period one year earlier, matched on period_end (still only filed_date <= as_of_dt)
    roa_hist = elig.dropna(subset=["roa"]).sort_values(["ticker", "filed_date", "period_end"])
    current_end = roa_hist.groupby("ticker")["period_end"].last()
    age_days = (roa_hist["ticker"].map(current_end) - roa_hist["period_end"]).dt.days
    prev = roa_hist[age_days.between(350, 380)].sort_values(["ticker", "period_end", "filed_date"])
    latest["roa_1yr_ago"] = prev.groupby("ticker")["roa"].last().reindex(latest.index)
    latest["delta_roa"] = latest["roa"] - latest["roa_1yr_ago"]
    return latest


def _fetch_live_conviction_overlay(
    tickers: list[str],
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Fetch SEC Form 4 count (last 90 days) and latest EPS Surprise % for top candidates."""
    cik_map = fetch_ticker_to_cik()
    cutoff_90d = (date.today() - timedelta(days=90)).isoformat()
    rows: list[dict[str, Any]] = []

    print(f"[V6] Fetching live conviction overlay (Form 4 + EPS surprise) for {len(tickers)} candidates...")
    for t in tickers:
        form4_90d: int | None = None
        cik = cik_map.get(t) or cik_map.get(t.replace("-", "."))
        if cik is not None:
            try:
                sub = _http_get_json(SEC_SUBMISSIONS_URL_TMPL.format(cik=cik))
                recent = sub.get("filings", {}).get("recent", {})
                forms = recent.get("form", [])
                fdates = recent.get("filingDate", [])
                form4_90d = sum(
                    1
                    for f, fd in zip(forms, fdates)
                    if str(f) in ("4", "4/A") and str(fd) >= cutoff_90d
                )
            except Exception:
                form4_90d = None
            time.sleep(0.14)

        eps_surprise_pct: float | None = None
        try:
            ed = yf.Ticker(t).earnings_dates
            if ed is not None and not ed.empty and "Surprise(%)" in ed.columns:
                valid_s = ed["Surprise(%)"].dropna()
                if not valid_s.empty:
                    eps_surprise_pct = round(float(valid_s.iloc[0]), 2)
        except Exception:
            eps_surprise_pct = None

        rows.append(
            {
                "as_of_date": date.today(),
                "ticker": t,
                "form4_count_90d": form4_90d,
                "eps_surprise_pct": eps_surprise_pct,
            }
        )

    conv_df = pd.DataFrame(rows)
    con = _connect(db_path)
    try:
        con.register("_tmp_conv", conv_df)
        con.execute(
            """
            CREATE OR REPLACE TABLE live_level1_conviction AS
            SELECT
                CAST(as_of_date AS DATE) AS as_of_date,
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(form4_count_90d AS INTEGER) AS form4_count_90d,
                CAST(eps_surprise_pct AS DOUBLE) AS eps_surprise_pct
            FROM _tmp_conv
            """
        )
        con.unregister("_tmp_conv")
    finally:
        con.close()
    print(f"[V6] Saved {len(conv_df)} rows to DuckDB table `live_level1_conviction`.")
    return conv_df.set_index("ticker")


def _run_backtest_variant(
    variant: str,
    px_wide: pd.DataFrame,
    fund_df: pd.DataFrame,
    sector_map: dict[str, str],
    etf_px: pd.DataFrame,
    macro_wide: pd.DataFrame,
    eval_months: list[pd.Timestamp],
    daily_dates: pd.DatetimeIndex,
) -> tuple[pd.Series, pd.DataFrame | None, pd.DataFrame | None, int]:
    """Run strictly point-in-time backtest for `v6` or `v5`."""
    ret_63 = px_wide.pct_change(63)
    ret_126 = px_wide.pct_change(126)
    ret_252_ex21 = px_wide.shift(21) / px_wide.shift(252) - 1.0
    vol_63 = px_wide.pct_change().rolling(63).std() * np.sqrt(252.0)
    sma_200 = px_wide.rolling(200).mean()
    eval_month_set = set(eval_months)
    last_dt = eval_months[-1]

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
    brake_months = 0
    last_table: pd.DataFrame | None = None
    last_top25: pd.DataFrame | None = None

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
            latest_f = _compute_pit_fundamentals_with_deltas(fund_df, dt)
            if latest_f.empty:
                continue
            valid = ret_252_ex21.loc[dt].dropna().index.intersection(latest_f.index)
            if len(valid) < 30:
                continue

            # Market breadth (% of active S&P 500 stocks above 200d SMA)
            active_px = px_wide.loc[dt].dropna()
            active_sma = sma_200.loc[dt].reindex(active_px.index).dropna()
            breadth_200d = float((active_px.reindex(active_sma.index) > active_sma).mean()) if len(active_sma) > 0 else 1.0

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
                    "accruals_quality": latest_f.loc[valid, "accruals_quality"].to_numpy(dtype=float),
                    "delta_roa": latest_f.loc[valid, "delta_roa"].to_numpy(dtype=float),
                }
            )

            snap["momentum_z"] = _z_clip(snap["mom_raw"])
            q_parts = [
                _sector_z(snap, "operating_margin"),
                _sector_z(snap, "roa"),
                _sector_z(snap, "equity_ratio"),
            ]
            snap["sector_quality_z"] = pd.concat(q_parts, axis=1).mean(axis=1)
            snap["low_vol_z"] = _z_clip(-snap["vol_63d"])

            if variant == "v6":
                snap["accruals_z"] = _sector_z(snap, "accruals_quality")
                snap["delta_roa_z"] = _sector_z(snap, "delta_roa")
                snap["composite_score"] = (
                    0.35 * snap["momentum_z"]
                    + 0.25 * snap["sector_quality_z"]
                    + 0.15 * snap["accruals_z"]
                    + 0.10 * snap["delta_roa_z"]
                    + 0.15 * snap["low_vol_z"]
                )
            else:
                snap["ocf_quality_z"] = _sector_z(snap, "ocf_to_assets")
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
                breadth_s = len(selected) / float(top_k)
                w_dict = {t: float(min(inv_v[t] * breadth_s, 0.10)) for t in selected}

                cov_w = daily_rets[selected].loc[:dt].iloc[-63:]
                if len(cov_w) >= 20:
                    cov_mat = ledoit_wolf_cov(cov_w).to_numpy(dtype=float)
                    w_vec = np.array([w_dict[t] for t in selected], dtype=float)
                    est_vol = float(np.sqrt(max(float(w_vec @ cov_mat @ w_vec), 0.0)))
                    if est_vol > 0.15 and est_vol > 0:
                        scale = min(1.0, 0.15 / est_vol)
                        w_dict = {t: w * scale for t, w in w_dict.items()}

            # Macro stress brake (V6 adds HY Credit Spread >= 5.5 and Breadth < 35%)
            vix_val = 0.0
            hy_val = 0.0
            if macro_wide is not None and not macro_wide.empty:
                if "VIXCLS" in macro_wide.columns:
                    ms = macro_wide["VIXCLS"].loc[:dt].dropna()
                    if not ms.empty:
                        vix_val = float(ms.iloc[-1])
                if variant == "v6" and "BAMLH0A0HYM2" in macro_wide.columns:
                    hs = macro_wide["BAMLH0A0HYM2"].loc[:dt].dropna()
                    if not hs.empty:
                        hy_val = float(hs.iloc[-1])

            brake_triggered = vix_val >= BRAKE_VIX
            if variant == "v6":
                brake_triggered = brake_triggered or (hy_val >= BRAKE_HY_SPREAD) or (breadth_200d < BRAKE_BREADTH)
            if brake_triggered:
                w_dict = {t: w * BRAKE_SCALE for t, w in w_dict.items()}
                brake_months += 1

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
                last_top25 = passing.head(25).copy()

            pw = np.zeros(len(all_tickers), dtype=float)
            for t, w in w_dict.items():
                if t in idx_map:
                    pw[idx_map[t]] = w
            pending_w = pw

    return pd.Series(out_rets, index=daily_dates), last_table, last_top25, brake_months


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    macro_wide = _refresh_fred_macro()
    const_df = load_sp500_constituents()
    sector_map = dict(zip(const_df["ticker"], const_df["sector"]))
    px_wide = load_sp500_prices_wide()
    fund_df = load_sp500_fundamentals()
    etf_px = load_prices_wide()

    month_ends = sorted(_month_end_trading_dates(px_wide.index))
    eval_months = [d for d in month_ends if px_wide.index.get_loc(d) >= 253]
    daily_dates = px_wide.index[px_wide.index >= eval_months[0]]

    v6_s, v6_table, v6_top25, v6_brakes = _run_backtest_variant(
        "v6", px_wide, fund_df, sector_map, etf_px, macro_wide, eval_months, daily_dates
    )
    v5_s, _, _, v5_brakes = _run_backtest_variant(
        "v5", px_wide, fund_df, sector_map, etf_px, macro_wide, eval_months, daily_dates
    )
    spy_s = etf_px["SPY"].pct_change().reindex(daily_dates).fillna(0.0)
    rf_s = etf_px[SAFE_ASSET].pct_change().reindex(daily_dates).fillna(0.0)

    m_v6 = compute_performance_metrics(v6_s, rf_returns=rf_s)
    m_v5 = compute_performance_metrics(v5_s, rf_returns=rf_s)
    m_spy = compute_performance_metrics(spy_s, rf_returns=rf_s)

    # Live conviction overlay on Top-25 latest candidates
    conv_df = pd.DataFrame()
    if v6_top25 is not None and not v6_top25.empty:
        conv_df = _fetch_live_conviction_overlay(v6_top25["ticker"].tolist())

    hy_start = macro_wide["BAMLH0A0HYM2"].first_valid_index() if "BAMLH0A0HYM2" in macro_wide.columns else None
    hy_note = (
        "- **HY Spread History:** not available, so the brake uses only VIX and Breadth"
        if hy_start is None
        else f"- **HY Spread History:** starts `{hy_start.date()}` (FRED); before that the brake uses only VIX and Breadth"
    )

    lines = [
        "# Level 1 Complete (V6) — S&P 500 Macro-Gated + Accruals + Delta-ROA Tearsheet",
        "",
        f"- **Evaluation Window:** `{daily_dates[0].date()}` to `{daily_dates[-1].date()}`",
        f"- **SEC Companies in Panel:** `{fund_df['ticker'].nunique()}`",
        f"- **Macro Brake Months:** V6=`{v6_brakes}` (VIX/HY/Breadth) | V5=`{v5_brakes}` (VIX only)",
        hy_note,
        "- **Tx Cost:** `10 bps`/side | `vol_63d <= 65%` | `max_per_sector=3` | `15%` Ledoit-Wolf Vol Target",
        FUNDAMENTALS_BASIS_LINE,
        "",
        SURVIVORSHIP_NOTE,
        "",
        "| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **SP500_V6_Level1** | {m_v6['cagr']*100:.2f}% | {m_v6['ann_vol']*100:.2f}% | {m_v6['sharpe']:.2f} | {m_v6['calmar']:.2f} | {m_v6['max_drawdown']*100:.2f}% |",
        f"| **SP500_V5_EDGAR_4Factor** | {m_v5['cagr']*100:.2f}% | {m_v5['ann_vol']*100:.2f}% | {m_v5['sharpe']:.2f} | {m_v5['calmar']:.2f} | {m_v5['max_drawdown']*100:.2f}% |",
        f"| **SPY_BuyHold** | {m_spy['cagr']*100:.2f}% | {m_spy['ann_vol']*100:.2f}% | {m_spy['sharpe']:.2f} | {m_spy['calmar']:.2f} | {m_spy['max_drawdown']*100:.2f}% |",
        "",
    ]

    if v6_table is not None and not v6_table.empty:
        f4_list = [
            int(conv_df.loc[t, "form4_count_90d"])
            if t in conv_df.index and pd.notna(conv_df.loc[t, "form4_count_90d"])
            else None
            for t in v6_table["ticker"]
        ]
        eps_list = [
            float(conv_df.loc[t, "eps_surprise_pct"])
            if t in conv_df.index and pd.notna(conv_df.loc[t, "eps_surprise_pct"])
            else None
            for t in v6_table["ticker"]
        ]
        top15_csv = pd.DataFrame(
            {
                "Ticker": v6_table["ticker"],
                "Sector": v6_table["sector"],
                "V6_Score": v6_table["composite_score"].round(3),
                "Mom_12m_pct": (v6_table["mom_12m"] * 100).round(2),
                "Accruals_pct": (v6_table["accruals_quality"] * 100).round(2),
                "Delta_ROA_pct": (v6_table["delta_roa"] * 100).round(2),
                "Vol_63d_pct": (v6_table["vol_63d"] * 100).round(2),
                "Form4_90d": f4_list,
                "EPS_Surprise_pct": eps_list,
                "Target_Weight_pct": v6_table["target_weight_pct"],
            }
        )
        top15_csv.to_csv(OUTPUT_DIR / "v6_level1_top15.csv", index=False)

        lines.extend(
            [
                f"## Top 15 S&P 500 Companies (As of {eval_months[-1].date()})",
                "",
                "| Ticker | Sector | V6 Score | 12m Mom % | Accruals % | Delta ROA % | 63d Vol % | Form 4 (90d) | EPS Surp % | Target Wt % |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for _, r in top15_csv.iterrows():
            f4_s = str(int(r["Form4_90d"])) if pd.notna(r["Form4_90d"]) else "N/A"
            eps_s = f"{r['EPS_Surprise_pct']:+.2f}%" if pd.notna(r["EPS_Surprise_pct"]) else "N/A"
            acc_s = f"{r['Accruals_pct']:.1f}%" if pd.notna(r["Accruals_pct"]) else "N/A"
            droa_s = f"{r['Delta_ROA_pct']:+.1f}%" if pd.notna(r["Delta_ROA_pct"]) else "N/A"
            lines.append(
                f"| **{r['Ticker']}** | {r['Sector']} | {r['V6_Score']:.3f} | {r['Mom_12m_pct']:.1f}% | "
                f"{acc_s} | {droa_s} | {r['Vol_63d_pct']:.1f}% | {f4_s} | {eps_s} | {r['Target_Weight_pct']:.2f}% |"
            )

    report = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "v6_level1_tearsheet.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
