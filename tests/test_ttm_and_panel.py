"""Regression tests: TTM fundamentals, cold-start data loading, TCA slippage and dashboard safety."""

from __future__ import annotations

import io
import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from quant_engine import alpaca_paper, bootstrap, edgar_client, pipeline, sp500_edgar
from quant_engine.edgar_client import (
    FUNDAMENTALS_BASIS_LINE,
    FUNDAMENTALS_TABLE,
    NET_INCOME_TAGS,
    _extract_ttm_series,
)
from quant_engine.sp500_edgar import _parse_sp500_facts
from quant_engine.sp500_v6_level1 import _compute_pit_fundamentals_with_deltas, macro_brake_status
from quant_engine.storage import missing_tables, save_macro_to_duckdb

REPO = Path(__file__).resolve().parents[1]
DASHBOARD = REPO / "src" / "quant_engine" / "dashboard.py"
TAGS = {
    "NetIncomeLoss": 5.0,
    "OperatingIncomeLoss": 8.0,
    "Revenues": 40.0,
    "NetCashProvidedByUsedInOperatingActivities": 6.0,
}


def _facts(fy_end_month: int, ytd_first: bool = True, growth: float = 0.0) -> dict:
    """SEC companyfacts of a company with constant assets and quarterly flows growing `growth` per quarter."""
    nodes: dict[str, list[dict]] = {k: [] for k in (*TAGS, "Assets", "StockholdersEquity")}
    ends = [pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0) for y in range(2021, 2027) for m in (3, 6, 9, 12)]
    for i, end in enumerate(ends):
        n = ((end.month - fy_end_month - 1) % 12) // 3 + 1
        form = "10-K" if n == 4 else "10-Q"
        filed = end + pd.Timedelta(days=50 if n == 4 else 32)
        base = {"end": str(end.date()), "filed": str(filed.date()), "form": form}
        nodes["Assets"].append({**base, "val": 100.0})
        nodes["StockholdersEquity"].append({**base, "val": 50.0})

        def start(quarters: int) -> str:
            return str((end - pd.offsets.MonthEnd(3 * quarters) + pd.Timedelta(days=1)).date())

        for tag, q in TAGS.items():
            values = [q * (1 + growth) ** (i - k) for k in range(n)]
            ytd = {**base, "start": start(n), "val": sum(values)}
            quarter = {**base, "start": start(1), "val": values[0]}
            if n in (1, 4) or tag.startswith("NetCash"):  # 10-K is annual; cash flow is only reported YTD
                nodes[tag].append(ytd)
            else:
                nodes[tag].extend([ytd, quarter] if ytd_first else [quarter, ytd])
    return {"facts": {"us-gaap": {k: {"units": {"USD": v}} for k, v in nodes.items()}}}


@pytest.mark.parametrize("ytd_first", [True, False])
@pytest.mark.parametrize("fy_end_month", [3, 6, 9, 12])
def test_flat_earnings_give_same_ratios_for_any_fiscal_calendar(fy_end_month: int, ytd_first: bool) -> None:
    fund = _parse_sp500_facts("X", _facts(fy_end_month, ytd_first))
    for as_of in pd.date_range("2025-03-31", "2026-12-24", freq="ME"):
        row = _compute_pit_fundamentals_with_deltas(fund, as_of).loc["X"]
        assert np.isclose(row["roa"], 0.20)
        assert np.isclose(row["delta_roa"], 0.0)
        assert np.isclose(row["operating_margin"], 0.20)
        assert np.isclose(row["accruals_quality"], 0.04)


def test_delta_roa_measures_one_full_year_of_growth() -> None:
    results = []
    for fy_end_month in (9, 12):
        fund = _parse_sp500_facts("X", _facts(fy_end_month, growth=0.02))
        results.append(_compute_pit_fundamentals_with_deltas(fund, pd.Timestamp("2026-12-24")).loc["X"])
    ttm = sum(5.0 * 1.02 ** (22 - k) for k in range(4)) / 100.0  # TTM at 2026-09-30, the 23rd quarter
    for row in results:
        assert np.isclose(row["roa"], ttm)
        assert np.isclose(row["delta_roa"], ttm - ttm / 1.02**4)


def _income(rows: list[tuple[str, str, str, str, float]]) -> dict:
    items = [dict(zip(("start", "end", "filed", "form", "val"), r)) for r in rows]
    return {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": items}}}}}


def test_ttm_uses_only_facts_filed_by_that_date() -> None:
    rows = [
        ("2023-01-01", "2023-03-31", "2023-05-01", "10-Q", 10.0),
        ("2023-01-01", "2023-12-31", "2024-02-15", "10-K", 100.0),
        ("2024-01-01", "2024-03-31", "2024-05-01", "10-Q", 30.0),
        ("2023-01-01", "2023-12-31", "2025-02-15", "10-K", 500.0),  # later restatement of 2023
    ]
    ttm = _extract_ttm_series(_income(rows), ("NetIncomeLoss",)).set_index(["period_end", "filed_date"])["val"]
    assert ttm[(pd.Timestamp("2024-03-31"), pd.Timestamp("2024-05-01"))] == 120.0


def test_ttm_is_omitted_when_it_cannot_be_built() -> None:
    rows = [("2024-01-01", "2024-03-31", "2024-05-01", "10-Q", 30.0)]
    assert _extract_ttm_series(_income(rows), ("NetIncomeLoss",)).empty


def test_net_income_falls_back_when_a_company_switches_tags() -> None:
    old = [
        ("2023-01-01", "2023-12-31", "2024-02-15", "10-K", 100.0),
        ("2023-01-01", "2023-03-31", "2023-05-01", "10-Q", 20.0),
    ]
    facts = _income([*old, ("2024-01-01", "2024-03-31", "2024-05-01", "10-Q", 30.0)])
    gaap = facts["facts"]["us-gaap"]
    gaap["ProfitLoss"] = gaap.pop("NetIncomeLoss")
    gaap["NetIncomeLoss"] = _income(old)["facts"]["us-gaap"]["NetIncomeLoss"]
    ttm = _extract_ttm_series(facts, NET_INCOME_TAGS)
    assert ttm.iloc[-1]["period_end"] == pd.Timestamp("2024-03-31") and ttm.iloc[-1]["val"] == 110.0


def test_ratio_no_longer_reported_becomes_missing() -> None:
    fund = _parse_sp500_facts("X", _facts(12))
    fund.loc[fund["period_end"] > "2024-12-31", "operating_margin"] = np.nan
    assert np.isclose(_compute_pit_fundamentals_with_deltas(fund, pd.Timestamp("2025-06-30")).loc["X", "operating_margin"], 0.2)
    row = _compute_pit_fundamentals_with_deltas(fund, pd.Timestamp("2026-12-24")).loc["X"]
    assert np.isnan(row["operating_margin"]) and np.isclose(row["roa"], 0.2)


def test_ttm_handles_52_53_week_fiscal_years() -> None:
    rows = [
        ("2022-09-25", "2022-12-31", "2023-02-03", "10-Q", 30.0),
        ("2022-09-25", "2023-09-30", "2023-11-03", "10-K", 97.0),
        ("2023-10-01", "2023-12-30", "2024-02-02", "10-Q", 34.0),
    ]
    ttm = _extract_ttm_series(_income(rows), ("NetIncomeLoss",))
    assert ttm.iloc[-1]["val"] == 101.0


@pytest.mark.parametrize(
    ("inputs", "label"),
    [
        ((None, None, None), "NO DATA"),
        ((15.0, None, 0.6), "NO DATA"),
        ((15.0, 3.0, 0.6), "NORMAL"),
        ((31.0, None, None), "DEFENSIVE (STOCKS -35%)"),
        ((15.0, 5.5, 0.6), "DEFENSIVE (STOCKS -35%)"),
        ((15.0, 3.0, 0.34), "DEFENSIVE (STOCKS -35%)"),
    ],
)
def test_macro_brake_never_reports_normal_without_data(inputs: tuple, label: str) -> None:
    assert macro_brake_status(*inputs) == label


def _macro(tmp_path: Path) -> Path:
    db = tmp_path / "q.duckdb"
    save_macro_to_duckdb(pd.DataFrame({"obs_date": ["2026-12-24"], "series_id": ["VIXCLS"], "value": [15.0]}), db)
    return db


def test_pipeline_downloads_when_db_exists_without_prices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Downloaded(Exception):
        pass

    def fake_ingest(**_: object) -> None:
        raise Downloaded

    monkeypatch.setattr(pipeline, "ingest_all_market_data", fake_ingest)
    with pytest.raises(Downloaded):
        pipeline.run_full_pipeline(db_path=_macro(tmp_path))


def test_v4_inputs_download_only_what_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "q.duckdb"
    calls: list[str] = []

    def market(db_path: Path) -> None:
        calls.append("market")
        with duckdb.connect(str(db_path)) as con:
            con.execute("CREATE OR REPLACE TABLE market_prices_daily AS SELECT 'SPY' AS ticker, current_date AS trade_date")
            con.execute("CREATE OR REPLACE TABLE macro_fred_daily AS SELECT 'VIXCLS' AS series_id")

    def loader(name: str, table: str):
        def run(tickers: list[str], db_path: Path) -> None:
            calls.append(name)
            with duckdb.connect(str(db_path)) as con:
                con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT unnest(?) AS ticker, current_date AS trade_date", [tickers])

        return run

    monkeypatch.setattr(bootstrap, "ingest_all_market_data", market)
    monkeypatch.setattr(bootstrap.edgar_client, "fetch_and_save_sec_fundamentals", loader("sec", FUNDAMENTALS_TABLE))
    monkeypatch.setattr(bootstrap.edgar_client, "fetch_and_save_equity_prices", loader("px", "equity_prices_daily"))
    bootstrap.ensure_v4_inputs(db)
    assert calls == ["market", "sec", "px"]
    bootstrap.ensure_v4_inputs(db)
    assert calls == ["market", "sec", "px"]
    bootstrap.ensure_v4_inputs(db, refresh=True)
    assert calls == ["market", "sec", "px"] * 2
    # A database from before the point-in-time universe lacks companies that are no longer among the largest.
    with duckdb.connect(str(db)) as con:
        con.execute("DELETE FROM equity_prices_daily WHERE ticker = 'GE'")
    bootstrap.ensure_v4_inputs(db)
    assert calls == ["market", "sec", "px"] * 2 + ["px"]
    # Another button refreshed the ETF prices alone.
    with duckdb.connect(str(db)) as con:
        con.execute("UPDATE equity_prices_daily SET trade_date = trade_date - 1")
    bootstrap.ensure_v4_inputs(db)
    assert calls[-2:] == ["sec", "px"] and calls.count("market") == 2


def test_sp500_ingest_resumes_and_refetches_old_filers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "q.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE sp500_constituents AS SELECT * FROM (VALUES ('A', 'x'), ('B', 'x')) t(ticker, sector)")
        sp500_edgar._ensure_table(con)
        con.execute(
            f"INSERT INTO {sp500_edgar.SP500_FUNDAMENTALS_TABLE} VALUES "
            "('A', current_date - 10, current_date - 40, '10-Q', 0, 0, 0, 0), "
            "('B', current_date - 200, current_date - 230, '10-Q', 0, 0, 0, 0)"
        )
    fetched: list[int] = []

    def fake_facts(cik: int) -> dict:
        fetched.append(cik)
        return _facts(12)

    monkeypatch.setattr(sp500_edgar, "fetch_ticker_to_cik", lambda: {"A": 1, "B": 2})
    monkeypatch.setattr(sp500_edgar, "fetch_facts", fake_facts)
    sp500_edgar.ingest_sp500_edgar(db)
    assert fetched == [2]
    fund = sp500_edgar.load_sp500_fundamentals(db)
    assert len(fund[fund["ticker"] == "A"]) == 1
    assert np.isclose(fund[fund["ticker"] == "B"]["roa"].iloc[-1], 0.2)  # old rows replaced, not duplicated
    assert not fund.duplicated(["ticker", "filed_date", "period_end", "form"]).any()


def test_sec_download_retries_transient_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    everything = _facts(12)
    everything["facts"]["us-gaap"]["Goodwill"] = {"description": 'not "Assets": {"units": 1}'}
    text = json.dumps({"facts": {"ifrs-full": {"Assets": "another standard"}, **everything["facts"]}})

    def flaky(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        calls.append(request.full_url)
        if len(calls) < 3:
            raise urllib.error.URLError("reset")
        return io.BytesIO(text.encode())

    monkeypatch.setattr(edgar_client.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(edgar_client.time, "sleep", lambda _: None)
    facts = edgar_client.fetch_facts(1)
    assert len(calls) == 3
    del everything["facts"]["us-gaap"]["Goodwill"]
    assert facts["facts"]["us-gaap"] == everything["facts"]["us-gaap"]  # only the needed items, from the right standard


def test_failed_download_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bootstrap, "ingest_all_market_data", lambda db_path: None)
    with pytest.raises(RuntimeError, match="market_prices_daily"):
        bootstrap.ensure_market_data(tmp_path / "q.duckdb")


def test_tca_records_real_slippage_once_per_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "q.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute(
            "CREATE TABLE market_prices_daily AS SELECT DATE '2026-12-24' AS trade_date, 'SPY' AS ticker, "
            "740.0 AS adj_close, 1.0 AS volume"
        )
        # Ledger created by the previous version, without order_id
        con.execute(
            "CREATE TABLE paper_fills_tca (filled_at TIMESTAMPTZ, ticker VARCHAR, side VARCHAR, expected_price DOUBLE, "
            "fill_price DOUBLE, qty DOUBLE, slippage_bps DOUBLE)"
        )
        con.execute("INSERT INTO paper_fills_tca VALUES (now(), 'SPY', 'BUY', 740, 740, 1, 0)")

    sent: list[dict] = []

    def fake_request(method: str, path: str, base_url: str = "", body: dict | None = None):
        if method == "POST":
            sent.append(body)
            return {"id": f"order-{len(sent)}"}
        fill = {"status": "filled", "side": "buy", "filled_qty": "2", "filled_at": "2026-12-28T14:30:01.123456Z"}
        return [
            {**fill, "id": "order-1", "symbol": "SPY", "filled_avg_price": "740.74", **sent[0]},
            {**fill, "id": "manual", "symbol": "XYZ", "filled_avg_price": "10", "client_order_id": "by-hand"},
        ]

    monkeypatch.setattr(alpaca_paper, "_alpaca_request", fake_request)
    orders = [{"symbol": s, "side": "buy", "notional": 100.0} for s in ("SPY", "XYZ")]
    orders = alpaca_paper.attach_reference_prices(orders, "2026-12-24", db)
    assert [o["ref_price"] for o in orders] == [740.0, None]
    alpaca_paper.submit_paper_rebalance(orders, dry_run=False)
    assert "client_order_id" not in sent[1]

    assert alpaca_paper.sync_tca_from_alpaca(db_path=db) == (1, 0, 1)
    assert alpaca_paper.sync_tca_from_alpaca(db_path=db) == (0, 1, 1)
    with duckdb.connect(str(db)) as con:
        rows = con.execute(
            "SELECT expected_price, slippage_bps FROM paper_fills_tca WHERE order_id = 'order-1'"
        ).fetchall()
    assert len(rows) == 1
    assert np.isclose(rows[0][0], 740.0) and np.isclose(rows[0][1], 10.0)


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """Dashboard as deployed: reports from the repo, no DuckDB, no local credentials."""
    shutil.copytree(REPO / "output", tmp_path / "output")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for var in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "DASHBOARD_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    return AppTest.from_file(str(DASHBOARD), default_timeout=60)


def _labels(app: AppTest) -> set[str]:
    return {b.label for b in app.button}


EXECUTE = "Execute Paper Rebalance"


def test_dashboard_without_database(app: AppTest) -> None:
    app.run()
    assert not app.exception
    assert next(m.value for m in app.metric if m.label == "Macro Brake") == "NO DATA"
    assert not any("](v4_final_equity_curve.png)" in m.value for m in app.markdown)
    assert EXECUTE in _labels(app)


def test_dashboard_flags_reports_from_before_the_ttm_fix(app: AppTest) -> None:
    reports = [Path("output") / f for f in ("v4_final_tearsheet.md", "v6_level1_tearsheet.md", "stress_test_report.md")]
    for path in reports:
        path.write_text("# Report\n")
    app.run()
    assert sum("Outdated" in w.value for w in app.warning) == 4  # three reports plus the V6 ranking table
    for path in reports:
        path.write_text(f"# Report\n\n{FUNDAMENTALS_BASIS_LINE}\n")
    app.run()
    assert not any("Outdated" in w.value for w in app.warning)


def test_stocks_without_eps_data_stay_visible_until_filtered(app: AppTest) -> None:
    csv = Path("output/v6_level1_top15.csv")
    df = pd.read_csv(csv)
    df["EPS_Surprise_pct"] = [5.0] + [np.nan] * (len(df) - 1)
    df.to_csv(csv, index=False)

    def rows() -> int:
        return len(next(d.value for d in app.dataframe if "V6_Score" in d.value.columns))

    app.run()
    assert rows() == len(df)
    next(n for n in app.number_input if n.label.startswith("Min EPS")).set_value(0.0).run()
    assert rows() == 1


def test_alpaca_actions_locked_when_deployed_without_password(app: AppTest) -> None:
    app.secrets["APCA_API_KEY_ID"] = "key"
    app.secrets["APCA_API_SECRET_KEY"] = "secret"
    app.run()
    assert not {EXECUTE, "Preview Paper Rebalance (Dry-Run)", "Sync Alpaca TCA Fills"} & _labels(app)
    assert any("DASHBOARD_PASSWORD" in w.value for w in app.warning)


def test_alpaca_actions_need_the_right_password(app: AppTest) -> None:
    app.secrets["APCA_API_KEY_ID"] = "key"
    app.secrets["DASHBOARD_PASSWORD"] = "contraseña"
    app.run()
    assert EXECUTE not in _labels(app)
    app.text_input[0].set_value("wrong").run()
    assert EXECUTE not in _labels(app)
    app.text_input[0].set_value("contraseña").run()
    assert EXECUTE in _labels(app)


def test_missing_tables_handles_absent_file(tmp_path: Path) -> None:
    assert missing_tables(("a", "b"), tmp_path / "none.duckdb") == ["a", "b"]
    assert not (tmp_path / "none.duckdb").exists()
