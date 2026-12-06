"""Deterministic day-count fraction calculations for fixed-income instruments.

Supports:
- 30/360 (US / ISDA Bond Basis)
- 30E/360 (Eurobond Basis)
- ACT/365F (Actual/365 Fixed)
- ACT/360 (Actual/360)
- ACT/ACT (Actual/Actual ISDA)
"""

from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCountConvention(str, Enum):
    """Supported market day-count conventions."""

    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT"

    @classmethod
    def parse(cls, value: str) -> "DayCountConvention":
        """Parse common market string aliases into a DayCountConvention."""
        normalized = value.strip().upper().replace(" ", "").replace("_", "/")
        aliases = {
            "30/360": cls.THIRTY_360,
            "30/360US": cls.THIRTY_360,
            "30U/360": cls.THIRTY_360,
            "BONDBASIS": cls.THIRTY_360,
            "30/360BONDBASIS": cls.THIRTY_360,
            "30E/360": cls.THIRTY_E_360,
            "30E/360EUROBOND": cls.THIRTY_E_360,
            "EUROBOND": cls.THIRTY_E_360,
            "ACT/365F": cls.ACT_365F,
            "ACT/365": cls.ACT_365F,
            "ACTUAL/365F": cls.ACT_365F,
            "ACTUAL/365FIXED": cls.ACT_365F,
            "ACT/360": cls.ACT_360,
            "ACTUAL/360": cls.ACT_360,
            "ACT/ACT": cls.ACT_ACT_ISDA,
            "ACT/ACTISDA": cls.ACT_ACT_ISDA,
            "ACTUAL/ACTUAL": cls.ACT_ACT_ISDA,
            "ACTUAL/ACTUALISDA": cls.ACT_ACT_ISDA,
        }
        if normalized in aliases:
            return aliases[normalized]
        raise ValueError(f"Unsupported day-count convention: {value!r}")


def is_leap_year(year: int) -> bool:
    """Return True if `year` is a Gregorian leap year."""
    return calendar.isleap(year)


def days_in_year(year: int) -> int:
    """Return 366 for leap years and 365 otherwise."""
    return 366 if is_leap_year(year) else 365


def days_in_month(year: int, month: int) -> int:
    """Return the number of calendar days in `(year, month)`."""
    return calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def _thirty_360_days(start: date, end: date, european: bool) -> int:
    """Compute day count under 30/360 Bond Basis or 30E/360 Eurobond Basis."""
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if european:
        if d1 == 31:
            d1 = 30
        if d2 == 31:
            d2 = 30
    else:
        # ISDA 2006 Section 4.16(f): 30/360 (Bond Basis)
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _act_act_isda(start: date, end: date) -> float:
    """Compute ACT/ACT (ISDA) year fraction by splitting at Jan 1 year boundaries."""
    if start.year == end.year:
        return (end - start).days / days_in_year(start.year)

    first_jan_1 = date(start.year + 1, 1, 1)
    last_jan_1 = date(end.year, 1, 1)

    first_part = (first_jan_1 - start).days / days_in_year(start.year)
    full_years = float(end.year - start.year - 1)
    last_part = (end - last_jan_1).days / days_in_year(end.year)
    return first_part + full_years + last_part


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention | str,
) -> float:
    """Compute the year fraction between `start` and `end` (`start <= end`).

    Raises:
        ValueError: If `end < start` or `convention` is unsupported.
    """
    if end < start:
        raise ValueError(f"end date ({end}) must be on or after start date ({start})")

    conv = (
        convention
        if isinstance(convention, DayCountConvention)
        else DayCountConvention.parse(convention)
    )

    if start == end:
        return 0.0

    if conv == DayCountConvention.THIRTY_360:
        return _thirty_360_days(start, end, european=False) / 360.0
    if conv == DayCountConvention.THIRTY_E_360:
        return _thirty_360_days(start, end, european=True) / 360.0
    if conv == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0
    if conv == DayCountConvention.ACT_360:
        return (end - start).days / 360.0
    if conv == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start, end)

    raise ValueError(f"Unsupported day-count convention: {convention!r}")
