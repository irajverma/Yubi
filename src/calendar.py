"""Business-day calendars and date-rolling adjustment rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from typing import Iterable


class BusinessDayConvention(str, Enum):
    """Standard business-day date-rolling conventions."""

    UNADJUSTED = "Unadjusted"
    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "Modified Following"
    PRECEDING = "Preceding"

    @classmethod
    def parse(cls, value: str) -> "BusinessDayConvention":
        """Parse common string representations into a BusinessDayConvention."""
        normalized = value.strip().upper().replace("_", " ").replace("-", " ")
        aliases = {
            "UNADJUSTED": cls.UNADJUSTED,
            "NONE": cls.UNADJUSTED,
            "FOLLOWING": cls.FOLLOWING,
            "MODIFIED FOLLOWING": cls.MODIFIED_FOLLOWING,
            "MODIFIEDFOLLOWING": cls.MODIFIED_FOLLOWING,
            "MOD FOLLOWING": cls.MODIFIED_FOLLOWING,
            "MF": cls.MODIFIED_FOLLOWING,
            "PRECEDING": cls.PRECEDING,
        }
        if normalized in aliases:
            return aliases[normalized]
        raise ValueError(f"Unsupported business-day convention: {value!r}")


@dataclass(frozen=True)
class Calendar:
    """Weekend + holiday calendar for business-day adjustments.

    `weekend_days` uses Python `date.weekday()` integers (Monday=0 .. Sunday=6).
    """

    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend_days: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))

    def __post_init__(self) -> None:
        if len(self.weekend_days) >= 7:
            raise ValueError("Calendar cannot mark all 7 days of the week as weekends")
        for wd in self.weekend_days:
            if wd < 0 or wd > 6:
                raise ValueError(f"Invalid weekday index {wd}; expected 0..6")

    @classmethod
    def with_holidays(cls, holidays: Iterable[date]) -> "Calendar":
        """Construct a standard Sat/Sun weekend calendar with the given holidays."""
        return cls(holidays=frozenset(holidays))

    def is_business_day(self, d: date) -> bool:
        """Return True if `d` is neither a weekend nor a holiday."""
        return d.weekday() not in self.weekend_days and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention | str) -> date:
        """Adjust `d` according to `convention` using this calendar."""
        conv = (
            convention
            if isinstance(convention, BusinessDayConvention)
            else BusinessDayConvention.parse(convention)
        )

        if conv == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if conv == BusinessDayConvention.FOLLOWING:
            return self._step_until_business_day(d, step=1)

        if conv == BusinessDayConvention.PRECEDING:
            return self._step_until_business_day(d, step=-1)

        if conv == BusinessDayConvention.MODIFIED_FOLLOWING:
            forward = self._step_until_business_day(d, step=1)
            if forward.month != d.month:
                return self._step_until_business_day(d, step=-1)
            return forward

        raise ValueError(f"Unsupported business-day convention: {convention!r}")

    def shift_business_days(self, d: date, n: int) -> date:
        """Shift `d` by `n` business days (positive=forward, negative=backward)."""
        if n == 0:
            return d
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def _step_until_business_day(self, d: date, step: int) -> date:
        cur = d
        # Bounded guard against pathological all-holiday ranges
        for _ in range(3660):
            if self.is_business_day(cur):
                return cur
            cur += timedelta(days=step)
        raise RuntimeError(f"No business day found within 10 years of {d}")


DEFAULT_CALENDAR = Calendar()
