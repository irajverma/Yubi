"""Deterministic street-convention bond pricing engine.

Precision & Rounding Choice:
- Internal calculations use IEEE-754 double precision (`float` / `float64`) with
  `math.fsum` for cash-flow aggregation. This provides ~15-16 significant digits
  (well below the 1e-12 yield-solver tolerance) while maintaining exact bit-level
  and numerical parity with the vectorized NumPy `float64` batch engine.
- Display/reporting layers may round prices to 6 decimal places (or 4/8 as configured),
  while core pricing functions return unrounded `float64` values so downstream risk
  and round-trip yield invariants hold without quantization drift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from src.calendar import Calendar, DEFAULT_CALENDAR
from src.daycount import year_fraction
from src.instruments import Bond
from src.schedule import CouponSchedule, validate_settlement


@dataclass(frozen=True)
class CashFlowItem:
    """Single future cash flow from settlement."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_amount: float
    principal_amount: float
    total_amount: float
    period_time: float  # Discounting exponent in compounding periods (f * t_years)
    year_time: float    # Approximate/convention time in years (period_time / f)


@dataclass(frozen=True)
class PriceBreakdown:
    """Complete pricing output for a single bond."""

    clean_price: float
    dirty_price: float
    accrued_interest: float
    yield_to_maturity: float
    periods_remaining: int


def _current_period_accrual_fraction(
    accrual_start: date,
    accrual_end: date,
    settlement: date,
    bond: Bond,
) -> float:
    """Return fraction of the current coupon period accrued as of `settlement`."""
    if settlement <= accrual_start:
        return 0.0
    if settlement >= accrual_end:
        return 1.0
    total_yf = year_fraction(accrual_start, accrual_end, bond.day_count)
    if total_yf <= 0.0:
        return 0.0
    accrued_yf = year_fraction(accrual_start, settlement, bond.day_count)
    frac = accrued_yf / total_yf
    return max(0.0, min(1.0, frac))


def accrued_interest(
    bond: Bond,
    settlement: date,
    calendar: Calendar = DEFAULT_CALENDAR,
    schedule: CouponSchedule | None = None,
) -> float:
    """Compute accrued interest as of `settlement`."""
    validate_settlement(bond.issue, bond.maturity, settlement)
    if bond.is_zero_coupon:
        return 0.0

    sched = schedule if schedule is not None else bond.schedule(calendar)
    current = None
    for period in sched.periods:
        if period.accrual_end > settlement:
            current = period
            break

    if current is None:
        raise ValueError(f"No future coupon period found for settlement={settlement}")

    if settlement <= current.accrual_start:
        return 0.0

    if current.is_stub:
        period_yf = year_fraction(current.accrual_start, current.accrual_end, bond.day_count)
        period_coupon = bond.face * bond.coupon_rate * period_yf
    else:
        period_coupon = bond.face * (bond.coupon_rate / bond.frequency)

    frac = _current_period_accrual_fraction(
        current.accrual_start, current.accrual_end, settlement, bond
    )
    return period_coupon * frac


def remaining_cash_flows(
    bond: Bond,
    settlement: date,
    calendar: Calendar = DEFAULT_CALENDAR,
    schedule: CouponSchedule | None = None,
) -> tuple[list[CashFlowItem], float]:
    """Return future cash flows from `settlement` and the current accrued interest.

    Each item includes `period_time`, the discounting exponent in compounding periods
    `f`, so that the street-convention present value at yield `y` is:
        `sum(cf.total_amount / (1.0 + y / f) ** cf.period_time)`
    """
    validate_settlement(bond.issue, bond.maturity, settlement)
    sched = schedule if schedule is not None else bond.schedule(calendar)

    rem = [p for p in sched.periods if p.accrual_end > settlement]
    if not rem:
        raise ValueError(f"Bond has no remaining periods after settlement={settlement}")

    f = float(bond.frequency)
    first = rem[0]

    accrual_frac = _current_period_accrual_fraction(
        first.accrual_start, first.accrual_end, settlement, bond
    )
    if first.is_stub:
        first_yf = year_fraction(first.accrual_start, first.accrual_end, bond.day_count)
        first_period_len = first_yf * f
    else:
        first_period_len = 1.0

    w_first = (1.0 - accrual_frac) * first_period_len

    # Accrued interest on the current period
    if bond.is_zero_coupon or settlement <= first.accrual_start:
        accrued = 0.0
    else:
        first_cpn = (
            bond.face * bond.coupon_rate * year_fraction(first.accrual_start, first.accrual_end, bond.day_count)
            if first.is_stub
            else bond.face * (bond.coupon_rate / f)
        )
        accrued = first_cpn * accrual_frac

    items: list[CashFlowItem] = []
    cum_periods = 0.0
    n_rem = len(rem)

    for idx, p in enumerate(rem):
        if idx == 0:
            cum_periods = w_first
        else:
            if p.is_stub:
                p_len = year_fraction(p.accrual_start, p.accrual_end, bond.day_count) * f
            else:
                p_len = 1.0
            cum_periods += p_len

        if bond.is_zero_coupon:
            cpn = 0.0
        elif p.is_stub:
            cpn = bond.face * bond.coupon_rate * year_fraction(p.accrual_start, p.accrual_end, bond.day_count)
        else:
            cpn = bond.face * (bond.coupon_rate / f)

        principal = bond.redemption_amount if idx == (n_rem - 1) else 0.0
        total = cpn + principal
        items.append(
            CashFlowItem(
                accrual_start=p.accrual_start,
                accrual_end=p.accrual_end,
                payment_date=p.payment_date,
                coupon_amount=cpn,
                principal_amount=principal,
                total_amount=total,
                period_time=cum_periods,
                year_time=cum_periods / f,
            )
        )

    return items, accrued


def dirty_price_from_cash_flows(
    cash_flows: list[CashFlowItem],
    frequency: int,
    ytm: float,
) -> float:
    """Discount a precomputed cash-flow list at annualized yield `ytm`."""
    base = 1.0 + ytm / float(frequency)
    if base <= 0.0:
        raise ValueError(f"Yield ({ytm}) must exceed -frequency ({-frequency}) so (1 + y/f) > 0")
    terms = [cf.total_amount * (base ** (-cf.period_time)) for cf in cash_flows]
    return math.fsum(terms)


def dirty_price_and_derivative(
    cash_flows: list[CashFlowItem],
    frequency: int,
    ytm: float,
) -> tuple[float, float]:
    """Compute dirty price and first derivative d(Dirty)/d(ytm) from cash flows."""
    f = float(frequency)
    base = 1.0 + ytm / f
    if base <= 0.0:
        raise ValueError(f"Yield ({ytm}) must exceed -frequency ({-frequency}) so (1 + y/f) > 0")

    inv_base = 1.0 / base
    price_terms: list[float] = []
    deriv_terms: list[float] = []
    for cf in cash_flows:
        df = base ** (-cf.period_time)
        pv = cf.total_amount * df
        price_terms.append(pv)
        deriv_terms.append(-cf.period_time * pv * inv_base / f)

    return math.fsum(price_terms), math.fsum(deriv_terms)


def price_bond(
    bond: Bond,
    settlement: date,
    ytm: float,
    calendar: Calendar = DEFAULT_CALENDAR,
    schedule: CouponSchedule | None = None,
) -> PriceBreakdown:
    """Compute clean price, dirty price, and accrued interest from yield-to-maturity."""
    cfs, accrued = remaining_cash_flows(bond, settlement, calendar=calendar, schedule=schedule)
    dirty = dirty_price_from_cash_flows(cfs, bond.frequency, ytm)
    clean = dirty - accrued
    return PriceBreakdown(
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        yield_to_maturity=ytm,
        periods_remaining=len(cfs),
    )


def clean_price(
    bond: Bond,
    settlement: date,
    ytm: float,
    calendar: Calendar = DEFAULT_CALENDAR,
) -> float:
    """Convenience wrapper returning clean price."""
    return price_bond(bond, settlement, ytm, calendar=calendar).clean_price


def dirty_price(
    bond: Bond,
    settlement: date,
    ytm: float,
    calendar: Calendar = DEFAULT_CALENDAR,
) -> float:
    """Convenience wrapper returning dirty price."""
    return price_bond(bond, settlement, ytm, calendar=calendar).dirty_price
