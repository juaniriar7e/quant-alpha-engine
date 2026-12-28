"""The stock book of V7: momentum + quality on the point-in-time S&P 500 (no survivorship bias).

The rules were fixed before the first backtest and are not tuned to its result. The report compares it with
SPY, RSP (a real equal-weight S&P 500 ETF) and random picks that follow the same portfolio rules.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_engine.backtest import _month_end_trading_dates, compute_performance_metrics
from quant_engine.data import download_yahoo
from quant_engine.schemas import SAFE_ASSET
from quant_engine.sp500_history import (
    get_latest_fundamentals_as_of,
    load_companies,
    load_history_fundamentals,
    load_members,
    members_as_of,
)

N_STOCKS = 50
KEEP_RANK = 75  # a holding is only sold when it drops below this rank
MAX_PER_SECTOR = 10
MOMENTUM_WEIGHT = QUALITY_WEIGHT = 0.50
TX_COST = 10.0 / 10_000.0  # per side
LOOKBACK_DAYS = 252
N_RANDOM = 200
MIN_COVERAGE = 0.93
UNTRADED_DAYS = 5  # without prices for this long, a stock no longer trades


@dataclass(frozen=True)
class Portfolio:
    returns: pd.Series
    holdings: dict[pd.Timestamp, list[str]]
    annual_turnover: float  # one-way
    weights: dict[str, float]  # from the last close on


def _z_clip(s: pd.Series, clip: float = 3.0) -> pd.Series:
    std = float(s.std(ddof=1))
    if not np.isfinite(std) or std == 0.0:
        return pd.Series(0.0, index=s.index)
    return ((s - float(s.mean())) / std).clip(-clip, clip)


def _sector_z(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("sector")[col].transform(lambda g: _z_clip(g.fillna(g.median())))


def score_snapshots(
    prices: pd.DataFrame,
    fundamentals: pd.DataFrame,
    members: pd.DataFrame,
    companies: pd.DataFrame,
    dates: list[pd.Timestamp],
) -> dict[pd.Timestamp, pd.DataFrame]:
    """Score every index member on each date, using only what was known on that date."""
    sectors = companies.set_index("ticker")["sector"]
    ret_63 = prices.pct_change(63, fill_method=None)
    ret_126 = prices.pct_change(126, fill_method=None)
    ret_12m = prices.shift(21) / prices.shift(LOOKBACK_DAYS) - 1.0
    vol_63 = prices.pct_change(fill_method=None).rolling(63).std() * np.sqrt(252.0)

    out: dict[pd.Timestamp, pd.DataFrame] = {}
    for dt in dates:
        latest = get_latest_fundamentals_as_of(fundamentals, dt).set_index("ticker")
        raw = pd.DataFrame(
            {
                "r63": ret_63.loc[dt],
                "r126": ret_126.loc[dt],
                "mom_12m": ret_12m.loc[dt],
                "vol_63d": vol_63.loc[dt].clip(lower=0.08),
            }
        ).dropna()
        ids = raw.index.intersection(members_as_of(members, companies, dt)).intersection(latest.index)
        snap = raw.loc[ids].copy()
        snap["sector"] = sectors.reindex(ids).fillna("Unknown")
        for col in ("operating_margin", "roa", "equity_ratio"):
            snap[col] = latest.loc[ids, col].astype(float)
        blended = 0.25 * snap["r63"] + 0.35 * snap["r126"] + 0.40 * snap["mom_12m"]
        snap["momentum_z"] = _z_clip(blended / snap["vol_63d"])
        quality = [_sector_z(snap, col) for col in ("operating_margin", "roa", "equity_ratio")]
        snap["quality_z"] = pd.concat(quality, axis=1).mean(axis=1)
        snap["score"] = MOMENTUM_WEIGHT * snap["momentum_z"] + QUALITY_WEIGHT * snap["quality_z"]
        out[dt] = snap.sort_values("score", ascending=False, kind="stable")
    return out


def select(ranked: list[str], sectors: dict[str, str], held: set[str]) -> list[str]:
    """Top names by rank with a sector cap; current holdings stay while ranked within `KEEP_RANK`."""
    chosen: dict[str, None] = {}
    per_sector: dict[str, int] = {}
    for ticker in itertools.chain((t for t in ranked[:KEEP_RANK] if t in held), ranked):
        if len(chosen) == N_STOCKS:
            break
        sector = sectors[ticker]
        if ticker in chosen or per_sector.get(sector, 0) >= MAX_PER_SECTOR:
            continue
        chosen[ticker] = None
        per_sector[sector] = per_sector.get(sector, 0) + 1
    return list(chosen)


class Simulator:
    """Monthly equal-weight portfolios on daily total returns. A delisted stock keeps its last price."""

    def __init__(self, prices: pd.DataFrame, dates: list[pd.Timestamp]) -> None:
        self.dates = dates
        self.col = {t: i for i, t in enumerate(prices.columns)}
        index = prices.index
        filled = prices.ffill().to_numpy(dtype=float)
        self.segments: list[tuple[pd.DatetimeIndex, np.ndarray]] = []
        for i, dt in enumerate(dates):
            end = dates[i + 1] if i + 1 < len(dates) else index[-1]
            days = index[(index > dt) & (index <= end)]
            start_px = filled[index.get_loc(dt)]
            with np.errstate(invalid="ignore", divide="ignore"):
                growth = filled[index.get_indexer(days)] / start_px
            self.segments.append((days, growth))

    def run(self, picks: dict[pd.Timestamp, list[str]]) -> Portfolio:
        parts: list[pd.Series] = []
        drifted = np.zeros(len(self.col))
        traded = 0.0
        for dt, (days, growth) in zip(self.dates, self.segments):
            target = np.zeros(len(self.col))
            target[[self.col[t] for t in picks[dt]]] = 1.0 / len(picks[dt])
            trade = float(np.abs(target - drifted).sum())
            if len(days) == 0:  # chosen at the last close
                drifted = target
                continue
            traded += trade
            value = np.nansum(growth * target, axis=1)
            daily = value / np.concatenate([[1.0], value[:-1]]) - 1.0
            daily[0] -= trade * TX_COST
            parts.append(pd.Series(daily, index=days))
            drifted = np.nan_to_num(growth[-1]) * target / value[-1]
        returns = pd.concat(parts)
        weights = {t: float(drifted[i]) for t, i in self.col.items() if drifted[i] > 0}
        return Portfolio(returns, picks, traded / 2.0 / (len(returns) / 252.0), weights)


def pick_portfolios(
    snaps: dict[pd.Timestamp, pd.DataFrame],
    ranking: dict[pd.Timestamp, list[str]] | None = None,
    recorded: dict[pd.Timestamp, list[str]] | None = None,
) -> dict[pd.Timestamp, list[str]]:
    """Portfolios for each date, from the V7 score or from another ranking (best first).

    The dates in `recorded` keep the stocks that were chosen at the time.
    """
    held: set[str] = set()
    out: dict[pd.Timestamp, list[str]] = {}
    for dt, snap in snaps.items():
        ranked = snap.index.tolist() if ranking is None else ranking[dt]
        if recorded and dt in recorded:
            out[dt] = recorded[dt]
        else:
            out[dt] = select(ranked, dict(zip(snap.index, snap["sector"])), held)
        held = set(out[dt])
    return out


def random_rankings(
    snaps: dict[pd.Timestamp, pd.DataFrame], persistence: float, seed: int
) -> dict[pd.Timestamp, list[str]]:
    """Rankings without information that drift slowly, so random picks trade about as much as V7."""
    rng = np.random.default_rng(seed)
    names = np.array(sorted({t for snap in snaps.values() for t in snap.index}), dtype=object)
    state = rng.normal(size=len(names))
    out: dict[pd.Timestamp, list[str]] = {}
    for dt, snap in snaps.items():
        state = persistence * state + np.sqrt(1.0 - persistence**2) * rng.normal(size=len(names))
        order = names[np.argsort(-state)]
        members = set(snap.index)
        out[dt] = [t for t in order if t in members]
    return out


def matched_persistence(sim: Simulator, snaps: dict[pd.Timestamp, pd.DataFrame], turnover: float) -> float:
    """Persistence whose random portfolios have the turnover closest to V7's, so costs are comparable."""
    grid = (0.0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)
    gap = {
        p: abs(sim.run(pick_portfolios(snaps, random_rankings(snaps, p, seed=10_000))).annual_turnover - turnover)
        for p in grid
    }
    return min(gap, key=gap.__getitem__)


def load_rsp(index: pd.DatetimeIndex) -> pd.Series | None:
    """Daily total returns of RSP, the real equal-weight S&P 500 ETF. None if the download fails."""
    try:
        start = (index[0] - pd.Timedelta(days=10)).date().isoformat()
        close = download_yahoo(["RSP"], start)[0]["RSP"]
    except Exception as exc:
        print(f"[V7] Warning: RSP could not be downloaded ({exc}).")
        return None
    returns = close.pct_change().reindex(index)
    if returns.isna().mean() > 0.02:
        print("[V7] Warning: RSP has too many missing days, so it is left out.")
        return None
    return returns.fillna(0.0)


def verdict(sharpe: float, spy: float, rsp: float | None, random_p95: float) -> str:
    """The bar set before the first run: beat SPY, RSP and 95% of random picks on Sharpe."""
    failed = [
        name
        for name, bar in (("SPY", spy), ("RSP", rsp), ("95% of random picks", random_p95))
        if bar is None or sharpe <= bar
    ]
    return "PASSED" if not failed else f"NOT PASSED (does not beat {', '.join(failed)})"


@dataclass(frozen=True)
class StockBook:
    """The backtest of the stock book, with what is needed to explain it."""

    portfolio: Portfolio
    weights: dict[str, float]  # what can be traded from the last close on
    snaps: dict[pd.Timestamp, pd.DataFrame]
    simulator: Simulator
    members: pd.DataFrame
    companies: pd.DataFrame
    coverage: float  # lowest monthly share of index members with data

    @property
    def last_signal(self) -> pd.Timestamp:
        return self.simulator.dates[-1]

    def table(self) -> pd.DataFrame:
        """The stocks of the last signal, best first."""
        picks = self.portfolio.holdings[self.last_signal]
        rows = self.snaps[self.last_signal].reindex(picks).sort_values("score", ascending=False)
        names = self.companies.drop_duplicates("ticker").set_index("ticker")["name"]
        return pd.DataFrame(
            {
                "Ticker": rows.index,
                "Company": names.reindex(rows.index).to_numpy(),
                "Sector": rows["sector"].to_numpy(),
                "V7_Score": rows["score"].round(3).to_numpy(),
                "Momentum_z": rows["momentum_z"].round(2).to_numpy(),
                "Quality_z": rows["quality_z"].round(2).to_numpy(),
                "Mom_12m_pct": (rows["mom_12m"] * 100).round(1).to_numpy(),
                "ROA_pct": (rows["roa"] * 100).round(1).to_numpy(),
            }
        )


def run_stock_book(prices: pd.DataFrame, recorded: dict[pd.Timestamp, list[str]] | None = None) -> StockBook:
    """Backtest on the stored data. `recorded` has the stocks already chosen at past signals."""
    members, companies = load_members(), load_companies()
    month_ends = sorted(_month_end_trading_dates(prices.index, complete_only=True))
    dates = [d for d in month_ends if prices.index.get_loc(d) > LOOKBACK_DAYS]
    snaps = score_snapshots(prices, load_history_fundamentals(), members, companies, dates)
    coverage = min(len(snap) / len(members_as_of(members, companies, dt)) for dt, snap in snaps.items())
    if coverage < MIN_COVERAGE:
        raise RuntimeError(f"Only {coverage:.0%} of index members have data in some month; refresh the inputs first.")
    picks = pick_portfolios(snaps, recorded=recorded)
    unknown = sorted({t for chosen in picks.values() for t in chosen} - set(prices.columns))
    if unknown:
        raise RuntimeError(f"There are no prices for {', '.join(unknown)}, which the portfolio holds; try again later.")

    sim = Simulator(prices, dates)
    portfolio = sim.run(picks)
    # The money of a company that was bought or closed waits in the safe asset until the next signal.
    trading = prices[list(portfolio.weights)].iloc[-UNTRADED_DAYS:].notna().any()
    weights = {t: w for t, w in portfolio.weights.items() if trading[t]}
    waiting = 1.0 - sum(weights.values())
    if waiting > 1e-9:
        weights[SAFE_ASSET] = waiting
    return StockBook(portfolio, weights, snaps, sim, members, companies, coverage)


def random_book_metrics(book: StockBook, rf: pd.Series) -> pd.DataFrame:
    """Performance of `N_RANDOM` books with the same rules and turnover, but random picks."""
    sim, snaps = book.simulator, book.snaps
    persistence = matched_persistence(sim, snaps, book.portfolio.annual_turnover)
    return pd.DataFrame(
        [
            compute_performance_metrics(
                sim.run(pick_portfolios(snaps, random_rankings(snaps, persistence, seed))).returns, rf_returns=rf
            )
            for seed in range(N_RANDOM)
        ]
    )
