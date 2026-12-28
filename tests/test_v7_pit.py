"""V7: historical membership, no look-ahead, portfolio rules and the dashboard tab."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from quant_engine import sp500_history as history
from quant_engine import sp500_v7_pit as v7

REPO = Path(__file__).resolve().parents[1]
DASHBOARD = REPO / "src" / "quant_engine" / "dashboard.py"


@pytest.fixture(scope="module")
def members() -> pd.DataFrame:
    return history.load_members()


@pytest.fixture(scope="module")
def companies() -> pd.DataFrame:
    return history.load_companies()


def test_membership_is_complete_and_includes_companies_that_left(members: pd.DataFrame, companies: pd.DataFrame) -> None:
    assert members.groupby("snapshot_date")["ticker"].nunique().between(495, 510).all()
    before = history.members_as_of(members, companies, pd.Timestamp("2023-01-31"))
    after = history.members_as_of(members, companies, pd.Timestamp("2023-04-28"))
    assert {"SIVB.OLD", "TWTR.OLD"} & set(before) == {"SIVB.OLD"}  # Twitter had already been acquired
    assert "SIVB.OLD" not in after


def test_membership_never_looks_ahead(members: pd.DataFrame, companies: pd.DataFrame) -> None:
    day_before = history.members_as_of(members, companies, pd.Timestamp("2022-12-30"))
    past_only = members[members["snapshot_date"] <= "2022-12-30"]
    assert day_before == history.members_as_of(past_only, companies, pd.Timestamp("2022-12-30"))
    assert history.members_as_of(members, companies, pd.Timestamp("2016-01-01")) == []


def test_one_share_class_per_company(members: pd.DataFrame, companies: pd.DataFrame) -> None:
    latest = history.members_as_of(members, companies, members["snapshot_date"].max())
    assert len({"GOOG", "GOOGL"} & set(latest)) == 1
    assert len({"FOX", "FOXA"} & set(latest)) == 1


def test_failed_bank_loses_everything() -> None:
    px = history._read_parquet("sp500_prices.parquet")
    svb = px[px["ticker"] == "SIVB.OLD"].sort_values("date")["adj_close"]
    assert svb.iloc[-1] / svb.iloc[-2] < 0.001


def test_every_member_has_a_company_row_and_prices(members: pd.DataFrame, companies: pd.DataFrame) -> None:
    px = history._read_parquet("sp500_prices.parquet")
    assert set(members["ticker"]) == set(companies["ticker"]) == set(px["ticker"])
    assert not companies["sector"].isna().any() and "Unknown" not in set(companies["sector"])


def test_old_snapshot_is_flagged(members: pd.DataFrame) -> None:
    last = members["snapshot_date"].max()
    assert not history.snapshot_is_old(last + pd.Timedelta(days=160))
    assert history.snapshot_is_old(last + pd.Timedelta(days=175))


def test_app_tables_take_precedence_and_predecessors_fill_the_past(monkeypatch: pytest.MonkeyPatch) -> None:
    ref = history._read_parquet("sp500_fundamentals.parquet")
    disney = ref[ref["ticker"] == "DIS"]
    current = disney[disney["filed_date"] >= pd.Timestamp("2019-05-01")].assign(roa=0.123)
    monkeypatch.setattr(history, "load_sp500_fundamentals", lambda _db: current.copy())
    out = history.load_history_fundamentals()
    out = out[out["ticker"] == "DIS"]
    assert (out.loc[out["filed_date"] >= "2019-05-01", "roa"].dropna() == 0.123).all()
    assert (out["filed_date"] < "2019-05-01").any()


def _world(n: int = 60, days: int = 400) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=days)
    names = [f"T{i:02d}" for i in range(n)]
    px = pd.DataFrame(100 * np.exp(rng.normal(0.0003, 0.015, (days, n)).cumsum(axis=0)), idx, names)
    fund = pd.DataFrame(
        {
            "ticker": np.repeat(names, 2),
            "filed_date": [idx[200], idx[320]] * n,
            "period_end": [idx[180], idx[300]] * n,
            "form": "10-Q",
            "operating_margin": rng.uniform(0, 0.4, 2 * n),
            "roa": rng.uniform(0, 0.2, 2 * n),
            "equity_ratio": rng.uniform(0.2, 0.8, 2 * n),
            "ocf_to_assets": 0.1,
        }
    )
    members = pd.DataFrame({"snapshot_date": idx[0], "ticker": names, "weight": 1.0 / n})
    companies = pd.DataFrame({"ticker": names, "sector": [f"S{i % 6}" for i in range(n)], "cik": range(n)})
    return px, fund, members, companies


def test_scores_use_only_information_known_on_the_date() -> None:
    px, fund, members, companies = _world()
    date = px.index[300]
    base = v7.score_snapshots(px, fund, members, companies, [date])[date]
    px2, fund2 = px.copy(), fund.copy()
    px2.iloc[301:] *= 5.0
    fund2.loc[fund2["filed_date"] > date, ["roa", "operating_margin"]] = 0.9
    changed = v7.score_snapshots(px2, fund2, members, companies, [date])[date]
    pd.testing.assert_frame_equal(base, changed)


def test_selection_respects_sector_cap_and_keeps_holdings() -> None:
    ranked = [f"T{i}" for i in range(200)]
    sectors = {t: f"S{i % 8}" for i, t in enumerate(ranked)}
    first = v7.select(ranked, sectors, held=set())
    assert first == ranked[: v7.N_STOCKS]
    held = {"T70", "T90"}
    kept = v7.select(ranked, sectors, held)
    assert "T70" in kept and "T90" not in kept and len(kept) == v7.N_STOCKS
    one_sector = v7.select(ranked, {t: "S0" for t in ranked}, held=set())
    assert len(one_sector) == v7.MAX_PER_SECTOR


def test_simulator_returns_costs_and_delisting() -> None:
    idx = pd.bdate_range("2024-01-31", periods=4)
    px = pd.DataFrame({"A": [100, 110, 121, 121.0], "B": [50, 50, np.nan, np.nan]}, idx)  # B stops trading
    sim = v7.Simulator(px, [idx[0]])
    out = sim.run({idx[0]: ["A", "B"]}).returns
    assert np.isclose(out.iloc[0], 0.05 - v7.TX_COST)
    assert np.isclose((1 + out.iloc[1:]).prod(), (0.5 * 1.21 + 0.5) / 1.05)


def test_simulator_charges_only_what_is_traded() -> None:
    idx = pd.bdate_range("2024-01-31", periods=3)
    px = pd.DataFrame({"A": [100.0, 100, 100], "B": [100.0, 100, 100]}, idx)
    out = v7.Simulator(px, [idx[0], idx[1]]).run({idx[0]: ["A", "B"], idx[1]: ["A", "B"]}).returns
    assert np.allclose(out, [-v7.TX_COST, 0.0])


def test_random_rankings_are_reproducible_and_only_hold_members() -> None:
    px, fund, members, companies = _world()
    snaps = v7.score_snapshots(px, fund, members, companies, [px.index[300], px.index[330]])
    a, b = (v7.random_rankings(snaps, 0.9, seed=3) for _ in range(2))
    assert a == b != v7.random_rankings(snaps, 0.9, seed=4)
    assert all(set(a[d]) == set(snaps[d].index) for d in snaps)


def test_verdict_needs_every_comparison() -> None:
    assert v7.verdict(0.9, 0.7, 0.6, 0.8) == "PASSED"
    assert "SPY" in v7.verdict(0.67, 0.73, 0.58, 0.60)
    assert "random" in v7.verdict(0.67, 0.60, 0.58, 0.67)
    assert "RSP" in v7.verdict(0.9, 0.7, None, 0.8)


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    shutil.copytree(REPO / "output", tmp_path / "output")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    return AppTest.from_file(str(DASHBOARD), default_timeout=60)


def test_dashboard_shows_v7(app: AppTest) -> None:
    app.run()
    assert not app.exception
    assert any("Pre-registered bar" in m.value for m in app.markdown)
    assert any(len(d.value) == v7.N_STOCKS and "V7_Score" in d.value.columns for d in app.dataframe)
    whole = next(d.value for d in app.dataframe if "Target_Weight_pct" in d.value.columns)
    assert np.isclose(whole["Target_Weight_pct"].sum(), 100.0, atol=0.5)
    assert (whole["Stock_Book_pct"] > 0).sum() >= v7.N_STOCKS


def test_dashboard_without_v7_results(app: AppTest) -> None:
    Path("output/v7_tearsheet.md").unlink()
    app.run()
    assert not app.exception
    assert any("Press Refresh V7" in i.value for i in app.info)


def test_dashboard_survives_an_update_with_old_modules_in_memory(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    import quant_engine.bootstrap as old

    monkeypatch.delattr(old, "ensure_v7_inputs")  # what a running app has in memory right after a deploy
    monkeypatch.setitem(sys.modules, "quant_engine.bootstrap", old)
    monkeypatch.setattr(sys, "_quant_engine_version", 0, raising=False)
    app.run()
    assert not app.exception
