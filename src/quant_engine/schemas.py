"""Strict Pydantic v2 data contracts for market data, macro regimes, and portfolio orders."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

RISK_UNIVERSE: tuple[str, ...] = (
    "SPY",  # US Large Cap (S&P 500)
    "QQQ",  # US Tech / Growth (Nasdaq 100)
    "IWM",  # US Small Cap (Russell 2000)
    "EFA",  # Developed International
    "EEM",  # Emerging Markets
    "XLK",  # Technology
    "XLF",  # Financials
    "XLV",  # Healthcare
    "XLE",  # Energy
    "XLI",  # Industrials
    "XLP",  # Consumer Staples
    "GLD",  # Gold
    "IEF",  # 7-10Y US Treasuries
)

SAFE_ASSET: str = "SHY"  # 1-3Y US Treasury / Cash Proxy
FULL_UNIVERSE: tuple[str, ...] = (*RISK_UNIVERSE, SAFE_ASSET)

FRED_SERIES: dict[str, str] = {
    "VIXCLS": "CBOE Volatility Index (VIX)",
    "T10Y2Y": "10Y-2Y Treasury Yield Spread",
    "DFF": "Effective Federal Funds Rate",
    "BAMLH0A0HYM2": "ICE BofA US High Yield Option-Adjusted Spread",
}


class StrategyConfig(BaseModel):
    """Explicit, auditable strategy hyperparameters (V2 Core-Satellite + Hysteresis)."""

    top_k: int = Field(default=4, ge=1, le=10)
    core_weight: float = Field(default=0.50, ge=0.0, le=1.0)
    rank_buffer: int = Field(default=2, ge=0, le=5)
    core_assets: tuple[str, ...] = ("SPY", "QQQ", "GLD")
    defensive_bond_asset: str = "IEF"
    max_single_weight: float = Field(default=0.35, gt=0.0, le=1.0)
    target_annual_vol: float = Field(default=0.14, gt=0.02, le=0.30)
    vol_lookback_days: int = Field(default=63, ge=20, le=252)
    trend_sma_days: int = Field(default=200, ge=50, le=252)
    tx_cost_bps: float = Field(default=10.0, ge=0.0, le=100.0)
    vix_stress_threshold: float = Field(default=30.0, ge=15.0, le=80.0)
    vix_stress_scale: float = Field(default=0.65, gt=0.0, le=1.0)
    max_leverage: float = Field(default=1.0, gt=0.0, le=1.0)  # Strictly unlevered (cash-funded)
    no_trade_band: float = Field(default=0.02, ge=0.0, le=0.20)
    enable_circuit_breaker: bool = True
    cb_vix_trigger: float = Field(default=35.0, ge=15.0, le=80.0)
    cb_vol_mult_trigger: float = Field(default=2.5, gt=0.5, le=10.0)
    cb_drawdown_trigger: float = Field(default=-0.12, lt=0.0, ge=-0.50)
    cb_scale_factor: float = Field(default=0.65, gt=0.0, le=1.0)
    cb_cooldown_days: int = Field(default=21, ge=1, le=60)


class OrderRecommendation(BaseModel):
    """Human-in-the-loop rebalance order for a single ticker."""

    ticker: str
    action: Literal["BUY", "SELL", "HOLD"]
    target_weight: float = Field(ge=0.0, le=1.0)
    current_weight: float = Field(ge=0.0, le=1.0)
    delta_weight: float
    target_notional_usd: float = Field(ge=0.0)
    delta_notional_usd: float
    est_shares: float
    last_close: float = Field(gt=0.0)
    reason: str


class MonthlyOrderSheet(BaseModel):
    """Auditable monthly rebalance sheet ready for human review or paper execution."""

    as_of_date: date
    signal_date: date  # the regime, VIX and reasons are from this day
    generated_at: datetime
    portfolio_value_usd: float = Field(gt=0.0)
    regime_label: Literal["RISK_ON", "CAUTIOUS", "STRESS_DEFENSIVE"]
    vix_level: float | None
    yield_curve_10y2y: float | None
    realized_portfolio_vol_est: float = Field(ge=0.0)
    cash_proxy_weight: float = Field(ge=0.0, le=1.0)
    orders: list[OrderRecommendation]
