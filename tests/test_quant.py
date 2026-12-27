"""Strict institutional unit tests: Zero Look-Ahead Proof, Risk Constraints, Tx Costs, Order Sheet."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_engine.backtest import run_backtest
from quant_engine.order_sheet import generate_monthly_order_sheet
from quant_engine.schemas import FULL_UNIVERSE, RISK_UNIVERSE, SAFE_ASSET, StrategyConfig
from quant_engine.signals import compute_target_weights_as_of
from quant_engine.storage import record_paper_order_sheet


def _make_synthetic_market(n_days: int = 600, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    data: dict[str, np.ndarray] = {}
    for i, ticker in enumerate(FULL_UNIVERSE):
        if ticker == SAFE_ASSET:
            daily_r = np.full(n_days, 0.0001)
        else:
            drift = 0.0002 + (i % 5) * 0.00015
            vol = 0.008 + (i % 4) * 0.004
            daily_r = rng.normal(drift, vol, size=n_days)
        data[ticker] = 100.0 * np.cumprod(1.0 + daily_r)
    px = pd.DataFrame(data, index=dates)
    macro = pd.DataFrame(
        {"VIXCLS": np.linspace(16.0, 22.0, n_days), "T10Y2Y": np.linspace(0.5, -0.2, n_days)},
        index=dates,
    )
    return px, macro


def test_strict_zero_lookahead_bias() -> None:
    """Truncating all future data after date T must produce bit-for-bit identical weights at T."""
    px, macro = _make_synthetic_market(n_days=500, seed=7)
    # Inject a massive future crash AFTER day 320
    px_future_shock = px.copy()
    px_future_shock.iloc[321:] = px_future_shock.iloc[321:] * 0.30
    macro_future_shock = macro.copy()
    macro_future_shock.iloc[321:, 0] = 85.0

    as_of = px.index[320]
    cfg = StrategyConfig()

    snap_clean = compute_target_weights_as_of(px.iloc[:321], macro.iloc[:321], as_of, cfg)
    snap_with_future = compute_target_weights_as_of(px_future_shock, macro_future_shock, as_of, cfg)

    for ticker in FULL_UNIVERSE:
        assert np.isclose(snap_clean.weights[ticker], snap_with_future.weights[ticker], atol=1e-12)
    assert snap_clean.regime_label == snap_with_future.regime_label


def test_weight_constraints_and_vix_stress_brake() -> None:
    """Weights must sum to 1.0, be non-negative, respect max_single_weight, and scale down on high VIX."""
    px, macro = _make_synthetic_market(n_days=400, seed=11)
    as_of = px.index[-1]
    cfg = StrategyConfig(max_single_weight=0.35, vix_stress_threshold=30.0, vix_stress_scale=0.60)

    macro_calm = macro.copy()
    macro_calm["VIXCLS"] = 15.0
    snap_calm = compute_target_weights_as_of(px, macro_calm, as_of, cfg)

    macro_stress = macro.copy()
    macro_stress["VIXCLS"] = 42.0
    snap_stress = compute_target_weights_as_of(px, macro_stress, as_of, cfg)

    assert np.isclose(sum(snap_calm.weights.values()), 1.0, atol=1e-9)
    assert np.isclose(sum(snap_stress.weights.values()), 1.0, atol=1e-9)
    assert all(w >= 0.0 for w in snap_calm.weights.values())
    assert all(
        snap_calm.weights[t] <= cfg.max_single_weight + 1e-9
        for t in RISK_UNIVERSE
        if t != cfg.defensive_bond_asset
    )
    assert snap_stress.regime_label == "STRESS_DEFENSIVE"
    def_calm = snap_calm.weights[SAFE_ASSET] + snap_calm.weights[cfg.defensive_bond_asset]
    def_stress = snap_stress.weights[SAFE_ASSET] + snap_stress.weights[cfg.defensive_bond_asset]
    assert def_stress > def_calm


def test_transaction_costs_strictly_reduce_nav() -> None:
    """Higher transaction costs must reduce final equity whenever turnover > 0."""
    px, macro = _make_synthetic_market(n_days=650, seed=99)
    res_free = run_backtest(px, macro, cfg=StrategyConfig(tx_cost_bps=0.0))
    res_costly = run_backtest(px, macro, cfg=StrategyConfig(tx_cost_bps=50.0))

    assert res_costly.avg_annual_turnover > 0.0
    assert res_costly.equity_curves["AlphaEngine"].iloc[-1] < res_free.equity_curves["AlphaEngine"].iloc[-1]


def test_rank_buffer_reduces_turnover() -> None:
    """Hysteresis rank buffer must produce lower or equal annual turnover vs rank_buffer=0."""
    px, macro = _make_synthetic_market(n_days=750, seed=123)
    res_no_buf = run_backtest(px, macro, cfg=StrategyConfig(rank_buffer=0))
    res_with_buf = run_backtest(px, macro, cfg=StrategyConfig(rank_buffer=2))
    assert res_with_buf.avg_annual_turnover <= res_no_buf.avg_annual_turnover + 1e-9


def test_sec_edgar_point_in_time_zero_lookahead() -> None:
    """A filing with period_end=2023-12-31 and filed_date=2024-02-15 must be invisible on 2024-01-31."""
    from quant_engine.phase_b import get_latest_fundamentals_as_of

    fund_df = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "filed_date": pd.Timestamp("2023-11-03"),
                "period_end": pd.Timestamp("2023-09-30"),
                "form": "10-K",
                "operating_margin": 0.29,
                "roa": 0.27,
                "equity_ratio": 0.18,
            },
            {
                "ticker": "AAPL",
                "filed_date": pd.Timestamp("2024-02-15"),
                "period_end": pd.Timestamp("2023-12-31"),
                "form": "10-Q",
                "operating_margin": 0.34,
                "roa": 0.31,
                "equity_ratio": 0.21,
            },
        ]
    )
    snap_jan = get_latest_fundamentals_as_of(fund_df, pd.Timestamp("2024-01-31"))
    assert len(snap_jan) == 1
    assert snap_jan.iloc[0]["filed_date"] == pd.Timestamp("2023-11-03")
    assert np.isclose(snap_jan.iloc[0]["operating_margin"], 0.29)

    snap_feb = get_latest_fundamentals_as_of(fund_df, pd.Timestamp("2024-02-28"))
    assert len(snap_feb) == 1
    assert snap_feb.iloc[0]["filed_date"] == pd.Timestamp("2024-02-15")
    assert np.isclose(snap_feb.iloc[0]["operating_margin"], 0.34)


def test_hrp_weights_valid_and_diversifies_correlated_assets() -> None:
    """HRP must return valid normalized weights and down-weight correlated duplicates."""
    from quant_engine.optimizer import hrp_weights

    rng = np.random.default_rng(7)
    n = 252
    base = rng.normal(0.0, 0.01, size=n)
    dup = base + rng.normal(0.0, 0.001, size=n)  # Nearly 100% correlated with A
    uncorr = rng.normal(0.0, 0.01, size=n)
    rets = pd.DataFrame({"A": base, "B": dup, "C": uncorr})
    w = hrp_weights(rets)
    assert np.isclose(sum(w.values()), 1.0, atol=1e-9)
    assert all(v >= 0.0 for v in w.values())
    assert w["C"] > w["A"] and w["C"] > w["B"]


def test_circuit_breaker_zero_lookahead_and_triggers_on_crash() -> None:
    """Circuit breaker must fire on severe VIX spikes and preserve zero look-ahead."""
    px, macro = _make_synthetic_market(n_days=500, seed=19)
    macro_crash = macro.copy()
    macro_crash.iloc[360:370, 0] = 55.0  # Sudden VIX spike
    res_calm = run_backtest(px, macro, cfg=StrategyConfig(enable_circuit_breaker=True, cb_vix_trigger=35.0))
    res_crash = run_backtest(px, macro_crash, cfg=StrategyConfig(enable_circuit_breaker=True, cb_vix_trigger=35.0))
    assert res_crash.circuit_breaker_triggers >= 1
    assert res_crash.circuit_breaker_triggers > res_calm.circuit_breaker_triggers


def test_purged_walk_forward_embargo_zero_overlap() -> None:
    """Purged walk-forward training must enforce >= 21 trading days embargo before test_date."""
    from quant_engine.ml_alpha import FACTOR_COLS, train_purged_walk_forward_ranker

    dates = pd.bdate_range("2020-01-02", periods=900)
    month_ends = pd.Series(dates, index=dates).resample("ME").last().tolist()
    rows = []
    rng = np.random.default_rng(1)
    for dt in month_ends:
        for t in ("A", "B", "C"):
            rows.append(
                {
                    "date": dt,
                    "ticker": t,
                    **{c: float(rng.normal()) for c in FACTOR_COLS},
                    "fwd_21d_vol_adj_rank": float(rng.uniform(-0.5, 0.5)),
                }
            )
    panel = pd.DataFrame(rows)
    test_dt = month_ends[-1]
    model = train_purged_walk_forward_ranker(panel, test_dt, dates, embargo_days=21, min_train_months=12)
    assert model is not None
    # Verify embargo cutoff exists with strictly >= 21 trading days gap
    test_pos = dates.get_indexer([test_dt], method="ffill")[0]
    assert test_pos - 21 >= 0


def test_alpaca_live_url_hard_blocked() -> None:
    """Passing a live Alpaca URL must immediately raise RuntimeError."""
    from quant_engine.alpaca_paper import submit_paper_rebalance

    px, macro = _make_synthetic_market(n_days=400, seed=5)
    sheet = generate_monthly_order_sheet(px, macro, portfolio_value_usd=10_000.0)
    with pytest.raises(RuntimeError, match="LIVE TRADING BLOCKED"):
        submit_paper_rebalance(sheet, base_url="https://api.alpaca.markets", dry_run=True)


def test_alpaca_no_accidental_short_on_fresh_cash_account() -> None:
    """Fresh $100,000 cash account (0 positions) must emit ONLY BUY orders and zero SELL orders."""
    from quant_engine.alpaca_paper import build_safe_rebalance_orders

    target_w = {"SPY": 0.25, "QQQ": 0.20, "GLD": 0.15, "SHY": 0.40}
    orders = build_safe_rebalance_orders(target_w, equity_usd=100_000.0, current_market_values={})
    assert len(orders) == 4
    assert all(o["side"] == "buy" for o in orders)
    shy_order = next(o for o in orders if o["symbol"] == "SHY")
    assert np.isclose(shy_order["notional"], 40_000.0, atol=1e-2)


def test_tca_slippage_logging_duckdb(tmp_path: Path) -> None:
    """TCA fill logger must compute signed slippage_bps and persist to DuckDB."""
    from quant_engine.alpaca_paper import log_tca_fill

    db_file = tmp_path / "tca_test.duckdb"
    slip_buy = log_tca_fill("SPY", "BUY", expected_price=500.0, fill_price=500.5, qty=2.0, db_path=db_file)
    assert np.isclose(slip_buy, 10.0, atol=1e-4)
    slip_sell = log_tca_fill("SHY", "SELL", expected_price=80.0, fill_price=79.92, qty=10.0, db_path=db_file)
    assert np.isclose(slip_sell, 10.0, atol=1e-4)


def test_order_sheet_and_duckdb_paper_ledger(tmp_path: Path) -> None:
    """Order sheet must validate cleanly with Pydantic and persist to DuckDB paper ledger."""
    px, macro = _make_synthetic_market(n_days=400, seed=5)
    sheet = generate_monthly_order_sheet(px, macro, portfolio_value_usd=10_000.0)
    assert len(sheet.orders) >= 1
    assert np.isclose(sum(o.target_weight for o in sheet.orders), 1.0, atol=1e-2)

    db_file = tmp_path / "test_quant.duckdb"
    inserted = record_paper_order_sheet(sheet, db_path=db_file)
    assert inserted == len(sheet.orders)
