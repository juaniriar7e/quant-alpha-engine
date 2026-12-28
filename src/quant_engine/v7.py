"""V7, the strategy of this app: 60% in an engine of ETFs with risk brakes and 40% in 50 S&P 500 stocks.

The ETF engine (`backtest.py`, `signals.py`) comes from V4. The stock book (`sp500_v7_pit.py`) replaces V4's six stocks.
The split and both sets of rules were fixed before the first joint backtest, and no other split was tried.

The report, the dashboard and the paper orders all use `run_v7`, so they cannot differ.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from quant_engine.backtest import BacktestResult, compute_performance_metrics, run_backtest
from quant_engine.edgar_client import FUNDAMENTALS_BASIS_LINE
from quant_engine.schemas import StrategyConfig
from quant_engine.sp500_history import _renames, load_history_prices, load_members
from quant_engine.sp500_v7_pit import (
    KEEP_RANK,
    MAX_PER_SECTOR,
    N_RANDOM,
    N_STOCKS,
    StockBook,
    load_rsp,
    random_book_metrics,
    run_stock_book,
    verdict,
)
from quant_engine.storage import DEFAULT_DB_PATH, load_macro_wide, load_prices_wide

OUTPUT_DIR = Path("output")
SIGNALS_PATH = OUTPUT_DIR / "v7_signals.csv"  # the stocks that the paper account was told to hold, by monthly signal
ETF_SHARE, STOCK_SHARE = 0.60, 0.40


@dataclass(frozen=True)
class V7Run:
    """The V7 backtest and the portfolio it holds now."""

    etf: BacktestResult
    stocks: StockBook
    returns: pd.DataFrame
    metrics: dict[str, dict[str, float]]

    @property
    def as_of(self) -> pd.Timestamp:
        return self.returns.index[-1]

    @property
    def last_signal(self) -> pd.Timestamp:
        return self.stocks.last_signal

    @property
    def target_weights(self) -> dict[str, float]:
        """Whole portfolio from the last close on."""
        out: dict[str, float] = {}
        for share, part in ((ETF_SHARE, self.etf.final_weights), (STOCK_SHARE, self.stocks.weights)):
            for ticker, w in part.items():
                out[ticker] = out.get(ticker, 0.0) + share * w
        return out


def read_signals(path: Path = SIGNALS_PATH, db_path: Path = DEFAULT_DB_PATH) -> dict[pd.Timestamp, list[str]]:
    """Stocks chosen at each recorded signal, under their current tickers."""
    if not path.exists():
        return {}
    df = pd.read_csv(path, parse_dates=["signal_date"])
    df["ticker"] = df["ticker"].replace(_renames(db_path))
    return {date: group["ticker"].tolist() for date, group in df.groupby("signal_date")}


def record_signal(run: V7Run, path: Path = SIGNALS_PATH) -> None:
    """Remember the stocks of the last signal.

    The backtest is repeated every day on data downloaded again. Without this, a price or a filing corrected later could
    change a choice already made and trade the paper account for no reason.
    """
    if run.last_signal in read_signals(path):
        return
    picks = run.stocks.portfolio.holdings[run.last_signal]
    rows = pd.DataFrame({"signal_date": run.last_signal.date(), "ticker": picks})
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)


def run_v7() -> V7Run:
    """Run both parts on the stored data."""
    etf_px, stock_px = load_prices_wide(), load_history_prices()
    if stock_px.index[-1] != etf_px.index[-1]:
        raise RuntimeError(
            f"Stock prices end on {stock_px.index[-1].date()} and ETF prices on {etf_px.index[-1].date()}; press Refresh V7."
        )
    stocks = run_stock_book(stock_px, read_signals())
    etf = run_backtest(etf_px, load_macro_wide(), cfg=StrategyConfig())
    days = stocks.portfolio.returns.index
    missing = days.difference(etf.daily_returns.index)
    if len(missing):
        raise RuntimeError(f"There are no ETF prices on {len(missing)} days, such as {missing[0].date()}; press Refresh V7.")

    engine = etf.daily_returns.loc[days]
    returns = pd.DataFrame(
        {
            "V7": ETF_SHARE * engine["AlphaEngine"] + STOCK_SHARE * stocks.portfolio.returns,
            "V7_ETF_Engine": engine["AlphaEngine"],
            "V7_Stock_Book": stocks.portfolio.returns,
            "SPY_BuyHold": engine["SPY_BuyHold"],
            "Balanced_60_40": engine["Balanced_60_40"],
        }
    )
    metrics = {c: compute_performance_metrics(returns[c], rf_returns=engine["SHY_Cash"]) for c in returns.columns}
    return V7Run(etf, stocks, returns, metrics)


def write_portfolio(run: V7Run) -> None:
    """Current portfolio for the dashboard: what the paper orders aim for."""
    rows = [
        {
            "Ticker": ticker,
            "ETF_Engine_pct": round(run.etf.final_weights.get(ticker, 0.0) * ETF_SHARE * 100, 2),
            "Stock_Book_pct": round(run.stocks.weights.get(ticker, 0.0) * STOCK_SHARE * 100, 2),
            "Target_Weight_pct": round(w * 100, 2),
        }
        for ticker, w in sorted(run.target_weights.items(), key=lambda x: -x[1])
        if w > 1e-4
    ]
    data = {"as_of": str(run.as_of.date()), "last_signal": str(run.last_signal.date()), "weights": rows}
    (OUTPUT_DIR / "v7_portfolio.json").write_text(json.dumps(data, indent=2) + "\n")


def _row(name: str, m: dict[str, float] | pd.Series) -> str:
    return (
        f"| **{name}** | {m['cagr']*100:.2f}% | {m['ann_vol']*100:.2f}% | {m['sharpe']:.2f} | "
        f"{m['calmar']:.2f} | {m['max_drawdown']*100:.2f}% |"
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run = run_v7()
    write_portfolio(run)
    days, rf = run.returns.index, run.etf.daily_returns["SHY_Cash"].loc[run.returns.index]
    metrics = dict(run.metrics)
    rsp = load_rsp(days)
    if rsp is not None:
        metrics["RSP_EqualWeight_ETF"] = compute_performance_metrics(rsp, rf_returns=rf)
    random_runs = random_book_metrics(run.stocks, rf)

    whole, book = metrics["V7"], metrics["V7_Stock_Book"]
    simple = {"SPY": metrics["SPY_BuyHold"]["sharpe"], "a plain 60/40": metrics["Balanced_60_40"]["sharpe"]}
    compared = ", ".join(f"{'above' if whole['sharpe'] > s else 'not above'} {name} (`{s:.2f}`)" for name, s in simple.items())
    random_p95 = float(random_runs["sharpe"].quantile(0.95))
    result = verdict(book["sharpe"], simple["SPY"], metrics.get("RSP_EqualWeight_ETF", {}).get("sharpe"), random_p95)
    beaten = float((random_runs["sharpe"] < book["sharpe"]).mean())
    history_end = load_members(current=False)["snapshot_date"].max()
    portfolio = run.stocks.portfolio

    lines = [
        "# V7 — ETF Engine + Point-in-Time S&P 500 Stocks",
        "",
        f"- **Evaluation Window:** `{days[0].date()}` to `{days[-1].date()}`",
        f"- **Portfolio:** `{ETF_SHARE:.0%}` ETF engine with risk brakes, `{STOCK_SHARE:.0%}` in `{N_STOCKS}` stocks",
        f"- **Sharpe:** `{whole['sharpe']:.2f}`, {compared}",
        f"- **Pre-registered bar of the stock book:** `{result}`",
        "- **Stock Universe:** index members on each date, including companies that later left it (no survivorship bias)",
        f"- **Membership Lists:** today's members `{run.stocks.members['snapshot_date'].max().date()}` | quarterly history up to "
        f"`{history_end.date()}` | lowest monthly data coverage `{run.stocks.coverage:.1%}`",
        f"- **Stock Rules:** equal weight, max `{MAX_PER_SECTOR}` per sector, monthly, sold below rank `{KEEP_RANK}`",
        f"- **Tx Cost:** `10 bps`/side | one-way turnover of the stock book `{portfolio.annual_turnover:.1f}x` per year",
        f"- **ETF Circuit Breaker Triggers since 2011:** `{run.etf.circuit_breaker_triggers}`",
        FUNDAMENTALS_BASIS_LINE,
        "",
        "| Strategy | CAGR | Ann. Vol | Sharpe | Calmar | Max Drawdown |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        *[_row(name, m) for name, m in metrics.items()],
        _row(f"Random stock books (mean of {N_RANDOM})", random_runs.mean()),
        "",
        f"The stock book has a higher Sharpe than `{beaten:.0%}` of random ones built with the same rules "
        f"(95th percentile: `{random_p95:.2f}`).",
        "",
        "> **Caveats:** momentum + quality was chosen after seeing other variants on overlapping years, so this is not a "
        "clean out-of-sample test. Prices of delisted companies come from SEC files and their dividends are estimated. "
        "Two banks that do not file with the SEC (First Republic, Signature) cannot be scored.",
    ]
    run.stocks.table().to_csv(OUTPUT_DIR / "v7_stocks.csv", index=False)
    growth = (1.0 + run.returns[["V7", "SPY_BuyHold", "Balanced_60_40"]]).cumprod().resample("ME").last()
    growth.index = growth.index.date
    growth.round(4).to_csv(OUTPUT_DIR / "v7_growth.csv", index_label="month")
    report = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "v7_tearsheet.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
