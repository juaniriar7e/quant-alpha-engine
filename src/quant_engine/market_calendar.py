"""Trading days of the New York Stock Exchange: the last close available, and whether a month has ended.

Unscheduled closures (e.g. a storm) are not known here.
"""

from __future__ import annotations

from datetime import time

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)
from pandas.tseries.offsets import CustomBusinessDay

_PRICES_READY = time(16, 20)  # New York time, shortly after the closing auction


class _NyseHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),  # a Saturday is not moved to Friday
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-06-19", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


SESSION = CustomBusinessDay(calendar=_NyseHolidays())


def last_completed_session(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """The latest day with a final closing price. `now` must have a time zone."""
    ny = (now or pd.Timestamp.now(tz="UTC")).tz_convert("America/New_York")
    day = ny.normalize().tz_localize(None)
    return SESSION.rollback(day if ny.time() >= _PRICES_READY else day - pd.Timedelta(days=1))


def is_last_session_of_month(day: pd.Timestamp) -> bool:
    return (pd.Timestamp(day) + SESSION).month != pd.Timestamp(day).month
