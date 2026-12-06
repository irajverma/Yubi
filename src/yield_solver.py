"""Guaranteed-convergence yield-to-maturity solver (Newton-Raphson + bisection fallback)."""

from __future__ import annotations

from datetime import date

from src.calendar import Calendar, DEFAULT_CALENDAR
from src.instruments import Bond
from src.pricing import dirty_price_and_derivative, dirty_price_from_cash_flows, remaining_cash_flows
from src.schedule import CouponSchedule


def solve_yield(
    bond: Bond,
    settlement: date,
    price: float,
    is_clean: bool = True,
    tol: float = 1e-12,
    max_iter: int = 100,
    initial_guess: float | None = None,
    calendar: Calendar = DEFAULT_CALENDAR,
    schedule: CouponSchedule | None = None,
) -> float:
    """Solve for annualized yield-to-maturity given a clean or dirty bond price.

    Uses safeguarded Newton-Raphson inside a dynamically constructed monotonic
    bracket `[lo, hi]`, automatically falling back to bisection whenever a
    Newton step exits the bracket or stalls. Supports zero and negative yields
    down to `-frequency`.

    Raises:
        ValueError: If `price` results in non-positive dirty price, `tol <= 0`,
            or settlement is invalid.
    """
    if tol <= 0.0:
        raise ValueError(f"tol must be positive, got {tol}")

    cfs, accrued = remaining_cash_flows(bond, settlement, calendar=calendar, schedule=schedule)
    target_dirty = price + accrued if is_clean else price
    if target_dirty <= 0.0:
        raise ValueError(f"Target dirty price must be positive, got {target_dirty}")

    f = float(bond.frequency)
    domain_floor = -f

    def objective(y: float) -> float:
        return dirty_price_from_cash_flows(cfs, bond.frequency, y) - target_dirty

    # Construct valid bracket [lo, hi] where objective(lo) >= 0 >= objective(hi)
    lo = max(domain_floor + 1e-9, -0.5 * f)
    f_lo = objective(lo)
    for _ in range(80):
        if f_lo >= 0.0:
            break
        # Step half-way toward domain_floor (-frequency)
        lo = domain_floor + 0.5 * (lo - domain_floor)
        if lo <= domain_floor + 1e-14:
            lo = domain_floor + 1e-14
            f_lo = objective(lo)
            break
        f_lo = objective(lo)

    if f_lo < 0.0:
        raise ValueError(f"Unable to bracket lower yield bound for dirty price {target_dirty}")

    hi = max(0.5, bond.coupon_rate + 0.25)
    f_hi = objective(hi)
    for _ in range(80):
        if f_hi <= 0.0:
            break
        hi *= 2.0
        f_hi = objective(hi)

    if f_hi > 0.0:
        raise ValueError(f"Unable to bracket upper yield bound for dirty price {target_dirty}")

    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi

    # Initial guess inside (lo, hi)
    guess = bond.coupon_rate if initial_guess is None else initial_guess
    if not (lo < guess < hi):
        y = 0.5 * (lo + hi)
    else:
        y = guess

    prev_step = hi - lo
    price_tol = 1e-13 * max(1.0, target_dirty)

    for _ in range(max_iter):
        pv, dpv = dirty_price_and_derivative(cfs, bond.frequency, y)
        diff = pv - target_dirty

        if diff == 0.0:
            return y
        if abs(diff) <= price_tol and (hi - lo) <= tol * 100.0:
            return y
        if (hi - lo) <= tol:
            return 0.5 * (lo + hi)

        if diff > 0.0:
            lo = y
        else:
            hi = y

        # Safeguarded Newton step
        use_bisection = True
        y_newton = y
        if dpv != 0.0:
            step = diff / dpv
            y_newton = y - step
            if lo < y_newton < hi and abs(step) < 0.9 * prev_step:
                use_bisection = False
                prev_step = abs(step)
                if abs(step) <= tol and abs(diff) <= price_tol * 100.0:
                    return y_newton

        if use_bisection:
            y = 0.5 * (lo + hi)
            prev_step = hi - lo
        else:
            y = y_newton

    return 0.5 * (lo + hi)
