"""Official SEC EDGAR client: point-in-time XBRL facts.

Zero-lookahead guarantee: every fundamental fact is keyed by its SEC `filed` date
(when the public actually received the filing), NEVER by `period_end`.

Comparable-period guarantee: income, revenue and cash-flow facts are converted to
trailing twelve months (TTM). A 10-Q reports 3-month and year-to-date figures for the
same `period_end` while a 10-K reports 12 months, so raw values are not comparable.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import pandas as pd

SEC_HEADERS = {"User-Agent": "QuantAlphaEngine/1.0 (quant.research@local.dev)"}
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL_TMPL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# Ordered by priority. Companies switch tags over the years, so each concept needs its equivalents.
NET_INCOME_TAGS: tuple[str, ...] = (
    "NetIncomeLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
    "ProfitLoss",
)
EQUITY_TAGS: tuple[str, ...] = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
OCF_TAGS: tuple[str, ...] = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)
DIVIDEND_TAGS: tuple[str, ...] = ("CommonStockDividendsPerShareDeclared", "CommonStockDividendsPerShareCashPaid")
REVENUE_TAGS: tuple[str, ...] = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
)
FACT_TAGS = (*NET_INCOME_TAGS, *REVENUE_TAGS, *EQUITY_TAGS, *OCF_TAGS, *DIVIDEND_TAGS, "OperatingIncomeLoss", "Assets")
VALID_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}

FUNDAMENTALS_BASIS_LINE = "- **Fundamentals Basis:** `TTM` (trailing twelve months, point-in-time)"

_ANNUAL_MIN_DAYS, _ANNUAL_MAX_DAYS = 350, 380  # covers 52/53-week fiscal years
_DATE_TOLERANCE_DAYS = 10


def _http_get_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=SEC_HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def read_facts(text: str) -> dict[str, Any]:
    """The `FACT_TAGS` of a companyfacts file. The rest, hundreds of concepts per company, is never decoded."""
    found: dict[str, Any] = {}
    start = text.find('"us-gaap":')
    if start >= 0:
        decoder = json.JSONDecoder()
        for tag in FACT_TAGS:
            key = re.compile(rf'"{tag}":\s*').search(text, start)  # never inside a text value: quotes are escaped there
            if key:
                found[tag] = decoder.raw_decode(text, key.end())[0]
    return {"facts": {"us-gaap": found}}


def fetch_facts(cik: int, attempts: int = 3) -> dict[str, Any]:
    """Download companyfacts, retrying transient failures (404 means the company has none)."""
    req = urllib.request.Request(SEC_FACTS_URL_TMPL.format(cik=cik), headers=SEC_HEADERS)
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return read_facts(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404 or attempt == attempts:
                raise
        except OSError:
            if attempt == attempts:
                raise
        time.sleep(2.0 * attempt)
    raise AssertionError("unreachable")


def fetch_ticker_to_cik() -> dict[str, int]:
    """Fetch official SEC ticker -> integer CIK mapping."""
    payload = _http_get_json(SEC_TICKERS_URL)
    mapping: dict[str, int] = {}
    for entry in payload.values():
        ticker = str(entry.get("ticker", "")).upper().replace("-", ".")
        cik = entry.get("cik_str")
        if ticker and cik is not None:
            mapping[ticker] = int(cik)
    return mapping


def _extract_us_gaap_series(
    facts: dict[str, Any],
    tag_candidates: tuple[str, ...],
) -> pd.DataFrame:
    """Extract point-in-time balance-sheet USD facts, keyed by (period_end, filed_date, form).

    When several tags report the same key, the first in `tag_candidates` wins.
    Only for instant facts (assets, equity). Use `_extract_ttm_series` for income, revenue and cash flow.
    """
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    rows: list[dict[str, Any]] = []
    for tag in tag_candidates:
        node = us_gaap.get(tag)
        if not node:
            continue
        usd_items = node.get("units", {}).get("USD", [])
        for item in usd_items:
            form = item.get("form", "")
            filed = item.get("filed")
            end = item.get("end")
            val = item.get("val")
            if form not in VALID_FORMS or not filed or not end or val is None:
                continue
            rows.append(
                {
                    "period_end": end,
                    "filed_date": filed,
                    "form": form,
                    "val": float(val),
                    "tag": tag,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["period_end", "filed_date", "form", "val"])
    df = pd.DataFrame(rows)
    for col in ("period_end", "filed_date"):
        df[col] = pd.to_datetime(df[col], format="%Y-%m-%d")
    df = df.sort_values(["filed_date", "period_end"], kind="stable").drop_duplicates(
        subset=["period_end", "filed_date", "form"], keep="first"
    )
    return df[["period_end", "filed_date", "form", "val"]]


def _days(start: date, end: date) -> int:
    return (end - start).days + 1


def _near(a: date, b: date) -> bool:
    return abs((a - b).days) <= _DATE_TOLERANCE_DAYS


def _ttm_value(
    filing: dict[tuple[date, date], float],
    known: dict[tuple[date, date], float],
    end: date,
) -> float | None:
    """TTM value at `end`: the annual figure, or YTD + prior fiscal year - prior-year YTD."""
    starts = [s for s, e in filing if e == end and _days(s, e) <= _ANNUAL_MAX_DAYS]
    if not starts:
        return None
    start = min(starts)  # longest duration = year-to-date (or the full year)
    value = filing[(start, end)]
    if _days(start, end) >= _ANNUAL_MIN_DAYS:
        return value

    prior_years = [
        (s, e)
        for s, e in known
        if _ANNUAL_MIN_DAYS <= _days(s, e) <= _ANNUAL_MAX_DAYS and _near(e, start - timedelta(days=1))
    ]
    if not prior_years:
        return None
    prior_year = max(prior_years, key=lambda k: k[1])
    prior_ytd = [
        (s, e) for s, e in known if _near(s, prior_year[0]) and _near(e, end - timedelta(days=365))
    ]
    if not prior_ytd:
        return None
    prior = min(prior_ytd, key=lambda k: abs((k[1] - (end - timedelta(days=365))).days))
    return value + known[prior_year] - known[prior]


def _extract_ttm_series(facts: dict[str, Any], tag_candidates: tuple[str, ...]) -> pd.DataFrame:
    """Extract TTM USD flows keyed by (period_end, filed_date, form).

    Filings are replayed in `filed` order, so each value only uses facts public on that date. TTM is
    built within a single tag; when several tags give a value, the first in `tag_candidates` wins.
    Periods whose TTM cannot be built are omitted rather than approximated.
    """
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    best: dict[tuple[date, date, str], float] = {}
    for tag in tag_candidates:
        filings: dict[tuple[date, str], dict[tuple[date, date], float]] = defaultdict(dict)
        for item in us_gaap.get(tag, {}).get("units", {}).get("USD", []):
            form, val = item.get("form", ""), item.get("val")
            if form not in VALID_FORMS or val is None:
                continue
            if not (item.get("start") and item.get("end") and item.get("filed")):
                continue
            period = (date.fromisoformat(item["start"]), date.fromisoformat(item["end"]))
            filings[(date.fromisoformat(item["filed"]), form)][period] = float(val)

        known: dict[tuple[date, date], float] = {}
        for filed, form in sorted(filings):
            filing = filings[(filed, form)]
            known.update(filing)
            for end in {e for _, e in filing}:
                ttm = _ttm_value(filing, known, end)
                if ttm is not None:
                    best.setdefault((end, filed, form), ttm)

    df = pd.DataFrame(
        [(end, filed, form, val) for (end, filed, form), val in best.items()],
        columns=["period_end", "filed_date", "form", "val"],
    )
    df["period_end"] = pd.to_datetime(df["period_end"])
    df["filed_date"] = pd.to_datetime(df["filed_date"])
    return df.sort_values(["filed_date", "period_end", "form"]).reset_index(drop=True)
