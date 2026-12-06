"""Unit, edge-case, and property-based tests for day-count conventions."""

from datetime import date, timedelta

import pytest
from hypothesis import given, strategies as st

from src.daycount import (
    DayCountConvention,
    days_in_year,
    is_leap_year,
    year_fraction,
)


def test_known_reference_values() -> None:
    d1 = date(2023, 1, 15)
    d2 = date(2023, 7, 15)

    assert year_fraction(d1, d2, "30/360") == pytest.approx(180 / 360)
    assert year_fraction(d1, d2, "30E/360") == pytest.approx(180 / 360)
    # Jan(16) + Feb(28) + Mar(31) + Apr(30) + May(31) + Jun(30) + Jul(15) = 181 days
    assert year_fraction(d1, d2, "ACT/365F") == pytest.approx(181 / 365)
    assert year_fraction(d1, d2, "ACT/360") == pytest.approx(181 / 360)
    assert year_fraction(d1, d2, "ACT/ACT") == pytest.approx(181 / 365)


def test_thirty_360_vs_thirty_e_360_end_of_month() -> None:
    # d1=31 -> 30 in both; d2=31 -> 30 in both because d1==30
    assert year_fraction(date(2023, 1, 31), date(2023, 3, 31), "30/360") == pytest.approx(60 / 360)
    assert year_fraction(date(2023, 1, 31), date(2023, 3, 31), "30E/360") == pytest.approx(60 / 360)

    # d1=29 (<30), d2=31: 30/360 keeps d2=31 (62 days), 30E/360 sets d2=30 (61 days)
    assert year_fraction(date(2023, 1, 29), date(2023, 3, 31), "30/360") == pytest.approx(62 / 360)
    assert year_fraction(date(2023, 1, 29), date(2023, 3, 31), "30E/360") == pytest.approx(61 / 360)

    # d1=30, d2=31: both yield 60 days
    assert year_fraction(date(2023, 1, 30), date(2023, 3, 31), "30/360") == pytest.approx(60 / 360)
    assert year_fraction(date(2023, 1, 30), date(2023, 3, 31), "30E/360") == pytest.approx(60 / 360)


def test_february_and_leap_year_cases() -> None:
    assert is_leap_year(2024)
    assert not is_leap_year(2023)
    assert not is_leap_year(1900)
    assert is_leap_year(2000)

    # Non-leap Feb 28 -> Mar 1
    assert year_fraction(date(2023, 2, 28), date(2023, 3, 1), "ACT/365F") == pytest.approx(1 / 365)
    assert year_fraction(date(2023, 2, 28), date(2023, 3, 1), "ACT/ACT") == pytest.approx(1 / 365)
    assert year_fraction(date(2023, 2, 28), date(2023, 3, 1), "30/360") == pytest.approx(3 / 360)

    # Leap year Feb 28 -> Mar 1 (includes Feb 29 -> 2 actual days)
    assert year_fraction(date(2024, 2, 28), date(2024, 3, 1), "ACT/365F") == pytest.approx(2 / 365)
    assert year_fraction(date(2024, 2, 28), date(2024, 3, 1), "ACT/ACT") == pytest.approx(2 / 366)
    assert year_fraction(date(2024, 2, 29), date(2024, 3, 1), "ACT/ACT") == pytest.approx(1 / 366)


def test_act_act_isda_cross_year_leap_split() -> None:
    # 2023-07-01 to 2024-07-01: 184 days in 2023 (365) + 182 days in 2024 (366)
    d1 = date(2023, 7, 1)
    d2 = date(2024, 7, 1)
    expected = 184 / 365.0 + 182 / 366.0
    assert year_fraction(d1, d2, "ACT/ACT") == pytest.approx(expected, rel=0, abs=1e-15)

    # Multi-year span including full leap year 2024
    d3 = date(2023, 1, 1)
    d4 = date(2026, 1, 1)
    assert year_fraction(d3, d4, "ACT/ACT") == pytest.approx(3.0, rel=0, abs=1e-15)
    assert days_in_year(2024) == 366


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="end date"):
        year_fraction(date(2024, 5, 2), date(2024, 5, 1), "ACT/365F")
    with pytest.raises(ValueError, match="Unsupported day-count"):
        year_fraction(date(2024, 5, 1), date(2024, 5, 2), "30/365")


_DATE_ST = st.dates(min_value=date(1970, 1, 1), max_value=date(2100, 12, 31))


@given(d=_DATE_ST, conv=st.sampled_from(list(DayCountConvention)))
def test_zero_length_interval_is_zero(d: date, conv: DayCountConvention) -> None:
    assert year_fraction(d, d, conv) == 0.0


@given(
    d1=_DATE_ST,
    delta=st.integers(min_value=0, max_value=20000),
    conv=st.sampled_from(list(DayCountConvention)),
)
def test_non_negative_year_fraction(d1: date, delta: int, conv: DayCountConvention) -> None:
    d2 = d1 + timedelta(days=delta)
    assert year_fraction(d1, d2, conv) >= 0.0


@given(
    d1=_DATE_ST,
    delta1=st.integers(min_value=0, max_value=3650),
    delta2=st.integers(min_value=0, max_value=3650),
    conv=st.sampled_from(
        [
            DayCountConvention.ACT_365F,
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_ACT_ISDA,
        ]
    ),
)
def test_actual_conventions_are_additive(
    d1: date, delta1: int, delta2: int, conv: DayCountConvention
) -> None:
    d2 = d1 + timedelta(days=delta1)
    d3 = d2 + timedelta(days=delta2)
    lhs = year_fraction(d1, d2, conv) + year_fraction(d2, d3, conv)
    rhs = year_fraction(d1, d3, conv)
    assert lhs == pytest.approx(rhs, rel=1e-13, abs=1e-14)
