"""Fixed-income risk metrics, yield elasticity of price, and yield-shock sensitivity.

Note on Price Elasticity:
In bond analytics, "price elasticity" in the problem statement refers to the
**yield elasticity of price**:
    E_y = (dP / P) / (dy / y) = (y / P) * (dP / dy) = -y * ModifiedDuration
which measures the percentage change in dirty price per 1% relative change in yield.
Because point elasticity is zero at y = 0 (and relative shock dy/y is undefined at
y = 0), we expose both the analytical point elasticity and explicit yield-shock
sensitivity tables / price-vs-yield curves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Iterable

from src.calendar import Calendar, DEFAULT_CALENDAR
from src.instruments import Bond
from src.pricing import price_bond, remaining_cash_flows
from src.schedule import CouponSchedule


@dataclass(frozen=True)
class RiskMetrics:
    """Analytical risk measures at a given yield-to-maturity."""

    clean_price: float
    dirty_price: float
    accrued_interest: float
    yield_to_maturity: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    yield_elasticity: float  # (dP/P) / (dy/y) = -y * modified_duration


@dataclass(frozen=True)
class ShockPoint:
    """Explicit yield-shock scenario outcome."""

    shock_bps: float
    shocked_yield: float
    clean_price: float
    dirty_price: float
    price_change: float
    pct_price_change: float
    arc_elasticity: float | None  # (dP/P) / (dy/y), None when base yield == 0 or shock == 0


@dataclass(frozen=True)
class PriceYieldPoint:
    """Single point on a bond's price-vs-yield curve."""

    ytm: float
    clean_price: float
    dirty_price: float
    modified_duration: float
    convexity: float
    dv01: float
    yield_elasticity: float


def compute_risk(
    bond: Bond,
    settlement: date,
    ytm: float,
    calendar: Calendar = DEFAULT_CALENDAR,
    schedule: CouponSchedule | None = None,
) -> RiskMetrics:
    """Compute Macaulay/modified duration, convexity, DV01, and yield elasticity."""
    f = float(bond.frequency)
    base = 1.0 + ytm / f
    if base <= 0.0:
        raise ValueError(f"Yield ({ytm}) must exceed -frequency ({-bond.frequency})")

    cfs, accrued = remaining_cash_flows(bond, settlement, calendar=calendar, schedule=schedule)
    inv_base = 1.0 / base

    pv_terms: list[float] = []
    mac_terms: list[float] = []
    conv_terms: list[float] = []

    for cf in cfs:
        t_p = cf.period_time
        t_y = cf.year_time
        pv = cf.total_amount * (base ** (-t_p))
        pv_terms.append(pv)
        mac_terms.append(t_y * pv)
        conv_terms.append(t_p * (t_p + 1.0) * pv)

    dirty = math.fsum(pv_terms)
    clean = dirty - accrued
    macaulay = math.fsum(mac_terms) / dirty
    modified = macaulay * inv_base
    convexity = math.fsum(conv_terms) / (dirty * f * f * base * base)
    dv01 = modified * dirty * 1e-4
    yield_elasticity = 0.0 if ytm == 0.0 else -ytm * modified

    return RiskMetrics(
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        yield_to_maturity=ytm,
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=dv01,
        yield_elasticity=yield_elasticity,
    )


def yield_shock_sensitivity(
    bond: Bond,
    settlement: date,
    base_ytm: float,
    shock_bps_list: Iterable[float] = (-100.0, -50.0, -10.0, -1.0, 1.0, 10.0, 50.0, 100.0),
    calendar: Calendar = DEFAULT_CALENDAR,
    schedule: CouponSchedule | None = None,
) -> list[ShockPoint]:
    """Evaluate exact re-pricing and yield elasticity under explicit yield shocks (in bps)."""
    sched = schedule if schedule is not None else bond.schedule(calendar)
    base_res = price_bond(bond, settlement, base_ytm, calendar=calendar, schedule=sched)
    base_dirty = base_res.dirty_price

    results: list[ShockPoint] = []
    for bps in shock_bps_list:
        dy = bps * 1e-4
        shocked_y = base_ytm + dy
        shocked_res = price_bond(bond, settlement, shocked_y, calendar=calendar, schedule=sched)
        dp = shocked_res.dirty_price - base_dirty
        pct_dp = dp / base_dirty
        if base_ytm != 0.0 and dy != 0.0:
            arc_elast: float | None = pct_dp / (dy / base_ytm)
        else:
            arc_elast = None

        results.append(
            ShockPoint(
                shock_bps=float(bps),
                shocked_yield=shocked_y,
                clean_price=shocked_res.clean_price,
                dirty_price=shocked_res.dirty_price,
                price_change=dp,
                pct_price_change=pct_dp,
                arc_elasticity=arc_elast,
            )
        )
    return results


def price_yield_curve(
    bond: Bond,
    settlement: date,
    yields: Iterable[float],
    calendar: Calendar = DEFAULT_CALENDAR,
    schedule: CouponSchedule | None = None,
) -> list[PriceYieldPoint]:
    """Generate a price-and-risk profile across a grid of yields."""
    sched = schedule if schedule is not None else bond.schedule(calendar)
    points: list[PriceYieldPoint] = []
    for y in yields:
        m = compute_risk(bond, settlement, float(y), calendar=calendar, schedule=sched)
        points.append(
            PriceYieldPoint(
                ytm=float(y),
                clean_price=m.clean_price,
                dirty_price=m.dirty_price,
                modified_duration=m.modified_duration,
                convexity=m.convexity,
                dv01=m.dv01,
                yield_elasticity=m.yield_elasticity,
            )
        )
    return points
