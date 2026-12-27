"""Point-in-time Dual Momentum, Inverse-Volatility, Vol-Targeting, and Macro Regime Engine.

Strict zero-lookahead guarantee: every signal calculation slices `prices_wide.loc[:as_of_date]`
and `macro_wide.loc[:as_of_date]` before computing any return, moving average, covariance, or regime.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_engine.optimizer import hrp_weights, ledoit_wolf_cov
from quant_engine.schemas import RISK_UNIVERSE, SAFE_ASSET, StrategyConfig


@dataclass(frozen=True)
class SignalSnapshot:
    """Point-in-time target weights and diagnostic metadata as of a single rebalance date."""

    as_of_date: pd.Timestamp
    weights: dict[str, float]
    regime_label: str
    vix_level: float | None
    yield_curve_10y2y: float | None
    est_portfolio_vol: float
    passing_assets: list[str]
    scores: dict[str, float]
    satellite_holdings: tuple[str, ...] = ()


def _cap_and_redistribute(raw_weights: dict[str, float], max_weight: float) -> dict[str, float]:
    """Iteratively cap single-asset weights at `max_weight`; excess goes to safe asset later."""
    capped = {k: min(v, max_weight) for k, v in raw_weights.items()}
    return capped


def compute_target_weights_as_of(
    prices_wide: pd.DataFrame,
    macro_wide: pd.DataFrame | None,
    as_of_date: pd.Timestamp,
    cfg: StrategyConfig | None = None,
    prev_satellite_holdings: set[str] | None = None,
) -> SignalSnapshot:
    """Compute strictly point-in-time V2 Core-Satellite weights using ONLY data <= `as_of_date`."""
    cfg = cfg or StrategyConfig()
    ts = pd.Timestamp(as_of_date)

    # HARD POINT-IN-TIME SLICE: impossible to inspect any row after `as_of_date`.
    px = prices_wide.loc[:ts]
    if len(px) < 253:
        raise ValueError(f"Need at least 253 trading days up to {ts.date()}, got {len(px)}.")

    daily_rets = px.pct_change().dropna(how="all")

    # Safe asset (SHY) blended return benchmark for Absolute Momentum gate
    shy_px = px[SAFE_ASSET].dropna()
    shy_ret_63 = float(shy_px.iloc[-1] / shy_px.iloc[-64] - 1.0)
    shy_ret_126 = float(shy_px.iloc[-1] / shy_px.iloc[-127] - 1.0)
    shy_ret_252_ex21 = float(shy_px.iloc[-22] / shy_px.iloc[-253] - 1.0)
    shy_blended = 0.25 * shy_ret_63 + 0.35 * shy_ret_126 + 0.40 * shy_ret_252_ex21

    scores: dict[str, float] = {}
    vols: dict[str, float] = {}
    above_trend_map: dict[str, bool] = {}
    passing: list[str] = []

    for ticker in RISK_UNIVERSE:
        if ticker not in px.columns:
            continue
        series = px[ticker].dropna()
        if len(series) < 253:
            continue

        ret_63 = float(series.iloc[-1] / series.iloc[-64] - 1.0)
        ret_126 = float(series.iloc[-1] / series.iloc[-127] - 1.0)
        ret_252_ex21 = float(series.iloc[-22] / series.iloc[-253] - 1.0)
        blended_ret = 0.25 * ret_63 + 0.35 * ret_126 + 0.40 * ret_252_ex21

        ret_window = daily_rets[ticker].dropna().iloc[-cfg.vol_lookback_days :]
        ann_vol = float(ret_window.std(ddof=1) * np.sqrt(252.0)) if len(ret_window) >= 20 else 0.20
        ann_vol = max(ann_vol, 0.05)

        sma_200 = float(series.iloc[-cfg.trend_sma_days :].mean())
        above_trend = float(series.iloc[-1]) > sma_200
        beats_cash = blended_ret > shy_blended

        score = blended_ret / ann_vol
        scores[ticker] = round(score, 6)
        vols[ticker] = ann_vol
        above_trend_map[ticker] = above_trend

        if above_trend and beats_cash:
            passing.append(ticker)

    # Sort passing risk assets by risk-adjusted momentum descending
    ranked_passing = sorted(passing, key=lambda t: scores[t], reverse=True)

    # Satellite selection with Hysteresis Rank Buffer (reduces turnover, zero look-ahead)
    selected: list[str] = []
    if prev_satellite_holdings:
        buffer_cutoff = cfg.top_k + cfg.rank_buffer
        eligible_buffer = set(ranked_passing[:buffer_cutoff])
        for t in ranked_passing[:buffer_cutoff]:
            if t in prev_satellite_holdings and t in eligible_buffer and len(selected) < cfg.top_k:
                selected.append(t)
    for t in ranked_passing:
        if len(selected) >= cfg.top_k:
            break
        if t not in selected:
            selected.append(t)

    # Macro regime check (strictly <= as_of_date)
    vix_level: float | None = None
    yc_level: float | None = None
    if macro_wide is not None and not macro_wide.empty:
        m_slice = macro_wide.loc[:ts]
        if not m_slice.empty:
            if "VIXCLS" in m_slice.columns and m_slice["VIXCLS"].notna().any():
                vix_level = float(m_slice["VIXCLS"].dropna().iloc[-1])
            if "T10Y2Y" in m_slice.columns and m_slice["T10Y2Y"].notna().any():
                yc_level = float(m_slice["T10Y2Y"].dropna().iloc[-1])

    # Core Sleeve (cfg.core_weight): Inverse-63d-Vol across cfg.core_assets, trend-gated by 200d SMA
    # (prevents HRP from over-allocating to GLD in the 3-asset growth core)
    risk_weights: dict[str, float] = {}
    if cfg.core_weight > 0.0:
        avail_core = [t for t in cfg.core_assets if t in vols]
        if avail_core:
            core_inv = {t: 1.0 / vols[t] for t in avail_core}
            core_inv_sum = sum(core_inv.values())
            for t in avail_core:
                if above_trend_map.get(t, False):
                    risk_weights[t] = risk_weights.get(t, 0.0) + cfg.core_weight * (core_inv[t] / core_inv_sum)
                # Else: slice stays parked in defensive target

    # Satellite Sleeve (1.0 - cfg.core_weight): HRP + Ledoit-Wolf across selected momentum leaders
    sat_budget = 1.0 - cfg.core_weight
    if sat_budget > 0.0 and selected:
        sat_ret_w = daily_rets[selected].dropna().iloc[-cfg.vol_lookback_days :]
        sat_hrp = hrp_weights(sat_ret_w) if len(sat_ret_w) >= 15 else {t: 1.0 / len(selected) for t in selected}
        breadth_scale = len(selected) / float(cfg.top_k)
        for t in selected:
            w = sat_budget * sat_hrp[t] * breadth_scale
            risk_weights[t] = risk_weights.get(t, 0.0) + w

    # Apply single-asset cap
    if risk_weights:
        risk_weights = _cap_and_redistribute(risk_weights, cfg.max_single_weight)

    # Regime-adaptive volatility target: target_annual_vol in RISK_ON, 0.10 in CAUTIOUS
    is_cautious = len(selected) < cfg.top_k
    active_vol_target = min(cfg.target_annual_vol, 0.10) if is_cautious else cfg.target_annual_vol

    est_port_vol = 0.0
    active_tickers = [t for t, w in risk_weights.items() if w > 0.0]
    if active_tickers:
        cov_window = daily_rets[active_tickers].dropna().iloc[-cfg.vol_lookback_days :]
        if len(cov_window) >= 15:
            cov_mat = ledoit_wolf_cov(cov_window).to_numpy(dtype=float)
            w_vec = np.array([risk_weights[t] for t in active_tickers], dtype=float)
            port_var = float(w_vec @ cov_mat @ w_vec)
            est_port_vol = float(np.sqrt(max(port_var, 0.0)))
            if est_port_vol > active_vol_target and est_port_vol > 0:
                vol_scale = min(cfg.max_leverage, active_vol_target / est_port_vol)
                risk_weights = {t: w * vol_scale for t, w in risk_weights.items()}
                est_port_vol = est_port_vol * vol_scale

    # Macro VIX stress brake
    if vix_level is not None and vix_level >= cfg.vix_stress_threshold:
        regime_label = "STRESS_DEFENSIVE"
        risk_weights = {t: w * cfg.vix_stress_scale for t, w in risk_weights.items()}
        est_port_vol *= cfg.vix_stress_scale
    elif is_cautious:
        regime_label = "CAUTIOUS"
    else:
        regime_label = "RISK_ON"

    # Dynamic defensive target (strictly point-in-time <= as_of_date):
    # Park unallocated / defensive weight in IEF when bonds trend up and beat SHY; else SHY.
    defensive_target = SAFE_ASSET
    def_bond = cfg.defensive_bond_asset
    if def_bond in px.columns and len(px[def_bond].dropna()) >= 200:
        bond_s = px[def_bond].dropna()
        bond_sma200 = float(bond_s.iloc[-cfg.trend_sma_days :].mean())
        bond_ret_63 = float(bond_s.iloc[-1] / bond_s.iloc[-64] - 1.0)
        if float(bond_s.iloc[-1]) > bond_sma200 and bond_ret_63 > shy_ret_63:
            defensive_target = def_bond

    # Build full normalized weight vector summing strictly to 1.0
    full_weights: dict[str, float] = {t: 0.0 for t in (*RISK_UNIVERSE, SAFE_ASSET)}
    for t, w in risk_weights.items():
        full_weights[t] = float(w)
    risk_sum = sum(risk_weights.values())
    full_weights[defensive_target] = full_weights.get(defensive_target, 0.0) + max(0.0, 1.0 - risk_sum)

    # Final numerical normalization guard
    total_w = sum(full_weights.values())
    if total_w > 0:
        full_weights = {t: w / total_w for t, w in full_weights.items()}

    return SignalSnapshot(
        as_of_date=ts,
        weights=full_weights,
        regime_label=regime_label,
        vix_level=vix_level,
        yield_curve_10y2y=yc_level,
        est_portfolio_vol=round(est_port_vol, 4),
        passing_assets=ranked_passing,
        scores=scores,
        satellite_holdings=tuple(selected),
    )
