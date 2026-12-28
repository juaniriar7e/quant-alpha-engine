"""V7: momentum + quality on the point-in-time S&P 500 (no survivorship bias).

The rules were fixed before the first backtest and are not tuned to its result. Every run is compared with
SPY, RSP (a real equal-weight S&P 500 ETF) and random picks that follow the same portfolio rules.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from quant_engine.backtest import _month_end_trading_dates, compute_performance_metrics
from quant_engine.edgar_client import FUNDAMENTALS_BASIS_LINE
from quant_engine.phase_b import get_latest_fundamentals_as_of
from quant_engine.sp500_history import (
    load_companies,
    load_history_fundamentals,
    load_history_prices,
    load_members,
    members_as_of,
)
from quant_engine.sp500_v6_level1 import _sector_z, _z_clip
from quant_engine.storage import load_prices_wide

OUTPUT_DIR = Path("output")

N_STOCKS = 50
KEEP_RANK = 75  # a holding is only sold when it drops below this rank
MAX_PER_SECTOR = 10
MOMENTUM_WEIGHT = QUALITY_WEIGHT = 0.50
TX_COST = 10.0 / 10_000.0  # per side
LOOKBACK_DAYS = 252
N_RANDOM = 200
MIN_COVERAGE = 0.93


@dataclass(frozen=True)
class Portfolio:
    returns: pd.Series
    holdings: dict[pd.Timestamp, list[str]]
    annual_turnover: float  # one-way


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
            if len(days) == 0:
                continue
            traded += trade
            value = np.nansum(growth * target, axis=1)
            daily = value / np.concatenate([[1.0], value[:-1]]) - 1.0
            daily[0] -= trade * TX_COST
            parts.append(pd.Series(daily, index=days))
            drifted = np.nan_to_num(growth[-1]) * target / value[-1]
        returns = pd.concat(parts)
        return Portfolio(returns, picks, traded / 2.0 / (len(returns) / 252.0))


def pick_portfolios(
    snaps: dict[pd.Timestamp, pd.DataFrame], ranking: dict[pd.Timestamp, list[str]] | None = None
) -> dict[pd.Timestamp, list[str]]:
    """Portfolios for each date, from the V7 score or from another ranking (best first)."""
    held: set[str] = set()
    out: dict[pd.Timestamp, list[str]] = {}
    for dt, snap in snaps.items():
        ranked = snap.index.tolist() if ranking is None else ranking[dt]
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


def _load_rsp(index: pd.DatetimeIndex) -> pd.Series | None:
    """Daily total returns of RSP, the real equal-weight S&P 500 ETF. None if the download fails."""
    try:
        start = (index[0] - pd.Timedelta(days=10)).date().isoformat()
        close = yf.download("RSP", start=start, auto_adjust=True, progress=False)["Close"].squeeze("columns")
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


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prices = load_history_prices()
    members, companies = load_members(), load_companies()
    dates = [d for d in sorted(_month_end_trading_dates(prices.index)) if prices.index.get_loc(d) > LOOKBACK_DAYS]
    snaps = score_snapshots(prices, load_history_fundamentals(), members, companies, dates)
    coverage = min(len(snap) / len(members_as_of(members, companies, dt)) for dt, snap in snaps.items())
    if coverage < MIN_COVERAGE:
        raise RuntimeError(f"Only {coverage:.0%} of index members have data in some month; refresh the inputs first.")

    sim = Simulator(prices, dates)
    v7 = sim.run(pick_portfolios(snaps))
    index = v7.returns.index
    etf = load_prices_wide()
    spy = etf["SPY"].pct_change().reindex(index).fillna(0.0)
    rf = etf["SHY"].pct_change().reindex(index).fillna(0.0)
    rsp = _load_rsp(index)

    persistence = matched_persistence(sim, snaps, v7.annual_turnover)
    random_runs = pd.DataFrame(
        [
            compute_performance_metrics(
                sim.run(pick_portfolios(snaps, random_rankings(snaps, persistence, seed))).returns, rf_returns=rf
            )
            for seed in range(N_RANDOM)
        ]
    )

    curves = {"SP500_V7_PIT": v7.returns, "SPY_BuyHold": spy}
    if rsp is not None:
        curves["RSP_EqualWeight_ETF"] = rsp
    metrics = {name: compute_performance_metrics(r, rf_returns=rf) for name, r in curves.items()}
    m = metrics["SP500_V7_PIT"]
    random_p95 = float(random_runs["sharpe"].quantile(0.95))
    result = verdict(
        m["sharpe"], metrics["SPY_BuyHold"]["sharpe"], metrics.get("RSP_EqualWeight_ETF", {}).get("sharpe"), random_p95
    )
    beaten = float((random_runs["sharpe"] < m["sharpe"]).mean())

    snapshot, history_end = members["snapshot_date"].max(), load_members(current=False)["snapshot_date"].max()
    lines = [
        "# V7 — Point-in-Time S&P 500 Momentum + Quality",
        "",
        f"- **Evaluation Window:** `{index[0].date()}` to `{index[-1].date()}`",
        f"- **Pre-registered bar:** `{result}`",
        "- **Universe:** index members on each date, including companies that later left it (no survivorship bias)",
        f"- **Latest Membership List:** `{snapshot.date()}` | quarterly history up to `{history_end.date()}` | lowest monthly data coverage `{coverage:.1%}`",
        f"- **Rules:** `{N_STOCKS}` stocks, equal weight, max `{MAX_PER_SECTOR}` per sector, monthly, sold below rank `{KEEP_RANK}`",
        f"- **Tx Cost:** `10 bps`/side | one-way turnover `{v7.annual_turnover:.1f}x` per year",
        FUNDAMENTALS_BASIS_LINE,
        "",
        "| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, x in metrics.items():
        lines.append(
            f"| **{name}** | {x['cagr']*100:.2f}% | {x['ann_vol']*100:.2f}% | {x['sharpe']:.2f} | "
            f"{x['calmar']:.2f} | {x['max_drawdown']*100:.2f}% |"
        )
    r = random_runs.mean()
    lines += [
        f"| Random picks (mean of {N_RANDOM}) | {r['cagr']*100:.2f}% | {r['ann_vol']*100:.2f}% | {r['sharpe']:.2f} | "
        f"{r['calmar']:.2f} | {r['max_drawdown']*100:.2f}% |",
        "",
        f"V7 has a higher Sharpe than `{beaten:.0%}` of random portfolios built with the same rules "
        f"(95th percentile: `{random_p95:.2f}`).",
        "",
        "> **Caveats:** momentum + quality was chosen after seeing V6 variants on overlapping years, so this is not a "
        "clean out-of-sample test. Prices of delisted companies come from SEC files and their dividends are estimated. "
        "Two banks that do not file with the SEC (First Republic, Signature) cannot be scored.",
        "",
    ]

    latest = dates[-1]
    names = companies.set_index("ticker")["name"]
    table = snaps[latest].loc[v7.holdings[latest]]
    picks = pd.DataFrame(
        {
            "Ticker": table.index,
            "Company": names.reindex(table.index).to_numpy(),
            "Sector": table["sector"].to_numpy(),
            "V7_Score": table["score"].round(3).to_numpy(),
            "Momentum_z": table["momentum_z"].round(2).to_numpy(),
            "Quality_z": table["quality_z"].round(2).to_numpy(),
            "Mom_12m_pct": (table["mom_12m"] * 100).round(1).to_numpy(),
            "ROA_pct": (table["roa"] * 100).round(1).to_numpy(),
            "Target_Weight_pct": round(100.0 / len(table), 2),
        }
    ).sort_values("V7_Score", ascending=False)
    picks.to_csv(OUTPUT_DIR / "v7_portfolio.csv", index=False)
    lines += [
        f"## Portfolio (As of {latest.date()})",
        "",
        "| Ticker | Company | Sector | Score | 12m Mom % | ROA % |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for _, p in picks.iterrows():
        lines.append(
            f"| **{p['Ticker']}** | {p['Company']} | {p['Sector']} | {p['V7_Score']:.2f} | "
            f"{p['Mom_12m_pct']:.1f}% | {p['ROA_pct']:.1f}% |"
        )

    growth = (1.0 + pd.DataFrame(curves)).cumprod().resample("ME").last()
    growth.index = growth.index.date
    growth.round(4).to_csv(OUTPUT_DIR / "v7_growth.csv", index_label="month")
    report = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "v7_tearsheet.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
