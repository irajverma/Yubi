"""Coupon schedule generation with backward/forward rolling, stubs, EOM, and settlement logic."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum

from src.calendar import BusinessDayConvention, Calendar, DEFAULT_CALENDAR
from src.daycount import days_in_month, is_end_of_month


class StubType(str, Enum):
    """Stub placement rules when `(maturity - issue)` is not an exact multiple of period."""

    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


@dataclass(frozen=True)
class CouponPeriod:
    """Single coupon accrual and payment period."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    is_stub: bool = False


@dataclass(frozen=True)
class CouponSchedule:
    """Full bond schedule containing unadjusted accrual boundaries and adjusted payment dates."""

    periods: tuple[CouponPeriod, ...]
    unadjusted_dates: tuple[date, ...]
    payment_dates: tuple[date, ...]


def add_months(d: date, months: int, anchor_day: int, eom_rule: bool = True, anchor_is_eom: bool = False) -> date:
    """Shift date `d` by `months` (positive or negative), preserving anchor day and EOM rule."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    max_day = days_in_month(target_year, target_month)
    if eom_rule and anchor_is_eom:
        target_day = max_day
    else:
        target_day = min(anchor_day, max_day)
    return date(target_year, target_month, target_day)


def compute_settlement_date(
    trade_date: date,
    settle_days: int = 2,
    calendar: Calendar = DEFAULT_CALENDAR,
) -> date:
    """Compute settlement date as `trade_date + settle_days` business days."""
    if settle_days < 0:
        raise ValueError(f"settle_days must be non-negative, got {settle_days}")
    return calendar.shift_business_days(trade_date, settle_days)


def validate_settlement(issue: date, maturity: date, settlement: date) -> None:
    """Validate that settlement lies strictly before maturity and not before issue."""
    if maturity <= issue:
        raise ValueError(f"maturity ({maturity}) must be strictly after issue ({issue})")
    if settlement < issue:
        raise ValueError(f"settlement ({settlement}) cannot be before issue ({issue})")
    if settlement >= maturity:
        raise ValueError(f"Bond has matured: settlement ({settlement}) >= maturity ({maturity})")


def _generate_backward_dates(
    issue: date,
    maturity: date,
    months_per_period: int,
    eom_rule: bool,
    long_stub: bool,
) -> tuple[list[date], bool]:
    """Generate unadjusted coupon dates stepping backward from maturity."""
    anchor_day = maturity.day
    anchor_is_eom = is_end_of_month(maturity)

    dates_rev: list[date] = [maturity]
    step = 1
    while True:
        prev_d = add_months(
            maturity,
            -step * months_per_period,
            anchor_day=anchor_day,
            eom_rule=eom_rule,
            anchor_is_eom=anchor_is_eom,
        )
        if prev_d <= issue:
            break
        dates_rev.append(prev_d)
        step += 1

    has_stub = prev_d < issue
    if has_stub and long_stub and len(dates_rev) >= 2:
        # Merge the short front stub [issue, dates_rev[-1]] with the next regular period
        dates_rev.pop()

    dates_rev.append(issue)
    dates_rev.reverse()
    return dates_rev, has_stub


def _generate_forward_dates(
    issue: date,
    maturity: date,
    months_per_period: int,
    eom_rule: bool,
    long_stub: bool,
) -> tuple[list[date], bool]:
    """Generate unadjusted coupon dates stepping forward from issue."""
    anchor_day = issue.day
    anchor_is_eom = is_end_of_month(issue)

    dates: list[date] = [issue]
    step = 1
    while True:
        next_d = add_months(
            issue,
            step * months_per_period,
            anchor_day=anchor_day,
            eom_rule=eom_rule,
            anchor_is_eom=anchor_is_eom,
        )
        if next_d >= maturity:
            break
        dates.append(next_d)
        step += 1

    has_stub = next_d > maturity
    if has_stub and long_stub and len(dates) >= 2:
        # Merge the short back stub [dates[-1], maturity] with the previous regular period
        dates.pop()

    dates.append(maturity)
    return dates, has_stub


def generate_schedule(
    issue: date,
    maturity: date,
    frequency: int,
    business_day_convention: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING,
    calendar: Calendar = DEFAULT_CALENDAR,
    eom_rule: bool = True,
    stub_type: StubType = StubType.SHORT_FRONT,
    adjust_accrual: bool = False,
) -> CouponSchedule:
    """Generate a deterministic coupon schedule between `issue` and `maturity`.

    Args:
        issue: Bond dated / issue date.
        maturity: Bond maturity date (strictly after `issue`).
        frequency: Coupon payments per year (1=annual, 2=semi-annual, 4=quarterly, 12=monthly).
        business_day_convention: Rule for adjusting payment dates off weekends/holidays.
        calendar: Holiday/weekend calendar.
        eom_rule: If True and anchor date is end-of-month, preserve end-of-month rolling.
        stub_type: Stub placement rule when tenor is not an exact period multiple.
        adjust_accrual: If True, also business-day adjust accrual start/end boundaries.
    """
    if maturity <= issue:
        raise ValueError(f"maturity ({maturity}) must be strictly after issue ({issue})")
    if frequency not in (1, 2, 4, 12):
        raise ValueError(f"frequency must be one of (1, 2, 4, 12), got {frequency}")

    bdc = (
        business_day_convention
        if isinstance(business_day_convention, BusinessDayConvention)
        else BusinessDayConvention.parse(business_day_convention)
    )
    months_per_period = 12 // frequency

    if stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
        unadj, has_stub = _generate_backward_dates(
            issue,
            maturity,
            months_per_period,
            eom_rule=eom_rule,
            long_stub=(stub_type == StubType.LONG_FRONT),
        )
        stub_idx = 0 if has_stub else -1
    else:
        unadj, has_stub = _generate_forward_dates(
            issue,
            maturity,
            months_per_period,
            eom_rule=eom_rule,
            long_stub=(stub_type == StubType.LONG_BACK),
        )
        stub_idx = (len(unadj) - 2) if has_stub else -1

    periods: list[CouponPeriod] = []
    payment_dates: list[date] = []
    for i in range(len(unadj) - 1):
        raw_start = unadj[i]
        raw_end = unadj[i + 1]
        pay_d = calendar.adjust(raw_end, bdc)
        if adjust_accrual:
            acc_start = calendar.adjust(raw_start, bdc) if i > 0 else raw_start
            acc_end = pay_d
        else:
            acc_start = raw_start
            acc_end = raw_end

        periods.append(
            CouponPeriod(
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_d,
                is_stub=(i == stub_idx),
            )
        )
        payment_dates.append(pay_d)

    return CouponSchedule(
        periods=tuple(periods),
        unadjusted_dates=tuple(unadj),
        payment_dates=tuple(payment_dates),
    )
