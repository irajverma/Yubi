"""Unit and property tests for business-day calendars and adjustments."""

from datetime import date

import pytest
from hypothesis import given, strategies as st

from src.calendar import BusinessDayConvention, Calendar


def test_weekend_adjustments() -> None:
    cal = Calendar()
    sat = date(2025, 3, 15)  # Saturday
    sun = date(2025, 3, 16)  # Sunday
    mon = date(2025, 3, 17)  # Monday
    fri = date(2025, 3, 14)  # Friday

    assert cal.adjust(sat, BusinessDayConvention.UNADJUSTED) == sat
    assert cal.adjust(sat, BusinessDayConvention.FOLLOWING) == mon
    assert cal.adjust(sun, BusinessDayConvention.FOLLOWING) == mon
    assert cal.adjust(sat, BusinessDayConvention.PRECEDING) == fri
    assert cal.adjust(sun, BusinessDayConvention.PRECEDING) == fri
    assert cal.adjust(sat, BusinessDayConvention.MODIFIED_FOLLOWING) == mon


def test_modified_following_month_boundary() -> None:
    cal = Calendar()
    # 2025-05-31 is Saturday; Following would roll into June 2, so Modified Following rolls back to May 30
    sat_eom = date(2025, 5, 31)
    assert cal.adjust(sat_eom, BusinessDayConvention.FOLLOWING) == date(2025, 6, 2)
    assert cal.adjust(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2025, 5, 30)


def test_holiday_and_shift() -> None:
    cal = Calendar.with_holidays([date(2025, 3, 17), date(2025, 3, 14)])
    sat = date(2025, 3, 15)
    assert cal.adjust(sat, BusinessDayConvention.FOLLOWING) == date(2025, 3, 18)
    assert cal.adjust(sat, BusinessDayConvention.PRECEDING) == date(2025, 3, 13)
    assert cal.shift_business_days(date(2025, 3, 13), 2) == date(2025, 3, 19)
    assert cal.shift_business_days(date(2025, 3, 19), -2) == date(2025, 3, 13)


def test_invalid_calendar_and_convention() -> None:
    with pytest.raises(ValueError, match="all 7 days"):
        Calendar(weekend_days=frozenset(range(7)))
    with pytest.raises(ValueError, match="Unsupported business-day"):
        Calendar().adjust(date(2025, 3, 15), "BAD_CONV")


@given(
    d=st.dates(min_value=date(2000, 1, 1), max_value=date(2050, 12, 31)),
    conv=st.sampled_from(
        [
            BusinessDayConvention.FOLLOWING,
            BusinessDayConvention.MODIFIED_FOLLOWING,
            BusinessDayConvention.PRECEDING,
        ]
    ),
)
def test_adjusted_date_is_always_business_day(d: date, conv: BusinessDayConvention) -> None:
    cal = Calendar.with_holidays([date(2025, 1, 1), date(2025, 12, 25)])
    adj = cal.adjust(d, conv)
    assert cal.is_business_day(adj)
