"""Yield curve loading, discount factor interpolation, curve pricing, and Z-spread solver."""

from __future__ import annotations

import csv
import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path

from src.calendar import Calendar, DEFAULT_CALENDAR
from src.instruments import Bond
from src.pricing import remaining_cash_flows
from src.schedule import CouponSchedule


class InterpolationMethod(str, Enum):
    """Supported curve interpolation schemes."""

    LINEAR_RATE = "linear"
    LINEAR_DF = "linear_df"
    LOG_LINEAR_DF = "log_linear_df"

    @classmethod
    def parse(cls, value: str) -> "InterpolationMethod":
        norm = value.strip().lower().replace("-", "_")
        aliases = {
            "linear": cls.LINEAR_RATE,
            "linear_rate": cls.LINEAR_RATE,
            "linear_df": cls.LINEAR_DF,
            "log_linear": cls.LOG_LINEAR_DF,
            "log_linear_df": cls.LOG_LINEAR_DF,
        }
        if norm in aliases:
            return aliases[norm]
        raise ValueError(f"Unsupported interpolation method: {value!r}")


@dataclass(frozen=True)
class CurvePriceResult:
    """Bond valuation off a zero-coupon yield curve."""

    clean_price: float
    dirty_price: float
    accrued_interest: float
    z_spread: float


@dataclass(frozen=True)
class YieldCurve:
    """Zero-coupon yield curve with continuous compounding (`DF(t) = exp(-r(t) * t)`)."""

    tenors: tuple[float, ...]
    zero_rates: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.tenors) == 0:
            raise ValueError("YieldCurve requires at least one tenor point")
        if len(self.tenors) != len(self.zero_rates):
            raise ValueError("tenors and zero_rates must have equal length")

        # Sort by tenor if needed and validate strictly increasing positive tenors
        pairs = sorted(zip(self.tenors, self.zero_rates), key=lambda x: x[0])
        sorted_tenors = tuple(float(t) for t, _ in pairs)
        sorted_rates = tuple(float(r) for _, r in pairs)

        if sorted_tenors[0] <= 0.0:
            raise ValueError(f"All tenors must be strictly positive, got {sorted_tenors[0]}")
        for i in range(len(sorted_tenors) - 1):
            if sorted_tenors[i] >= sorted_tenors[i + 1]:
                raise ValueError(f"Duplicate tenor {sorted_tenors[i]} in YieldCurve")

        object.__setattr__(self, "tenors", sorted_tenors)
        object.__setattr__(self, "zero_rates", sorted_rates)

    @classmethod
    def from_csv(cls, path: str | Path) -> "YieldCurve":
        """Load a yield curve from a CSV with `tenor` (or `tenor_years`) and `yield` (or `zero_rate`) columns."""
        tenors: list[float] = []
        rates: list[float] = []
        with Path(path).open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"Empty CSV file: {path}")
            fields = {f.strip().lower(): f for f in reader.fieldnames}
            tenor_col = fields.get("tenor") or fields.get("tenor_years")
            rate_col = fields.get("yield") or fields.get("zero_rate") or fields.get("rate")
            if tenor_col is None or rate_col is None:
                raise ValueError(
                    f"Curve CSV must have tenor and yield columns, found {reader.fieldnames}"
                )
            for row in reader:
                tenors.append(float(row[tenor_col]))
                rates.append(float(row[rate_col]))
        return cls(tenors=tuple(tenors), zero_rates=tuple(rates))

    def zero_rate(
        self,
        t: float,
        method: InterpolationMethod | str = InterpolationMethod.LOG_LINEAR_DF,
    ) -> float:
        """Return interpolated continuous zero rate `r(t)` at maturity `t >= 0`."""
        if t < 0.0:
            raise ValueError(f"Tenor t must be non-negative, got {t}")
        if t == 0.0:
            return self.zero_rates[0]

        m = method if isinstance(method, InterpolationMethod) else InterpolationMethod.parse(method)
        if m == InterpolationMethod.LINEAR_RATE:
            return self._interp_linear_rate(t)

        df = self.discount_factor(t, method=m)
        return -math.log(df) / t

    def discount_factor(
        self,
        t: float,
        method: InterpolationMethod | str = InterpolationMethod.LOG_LINEAR_DF,
    ) -> float:
        """Return interpolated discount factor `DF(t)` at maturity `t >= 0`."""
        if t < 0.0:
            raise ValueError(f"Tenor t must be non-negative, got {t}")
        if t == 0.0:
            return 1.0

        m = method if isinstance(method, InterpolationMethod) else InterpolationMethod.parse(method)
        if m == InterpolationMethod.LINEAR_RATE:
            r = self._interp_linear_rate(t)
            return math.exp(-r * t)
        if m == InterpolationMethod.LOG_LINEAR_DF:
            return self._interp_log_linear_df(t)
        if m == InterpolationMethod.LINEAR_DF:
            return self._interp_linear_df(t)

        raise ValueError(f"Unsupported interpolation method: {method!r}")

    def _interp_linear_rate(self, t: float) -> float:
        if t <= self.tenors[0]:
            return self.zero_rates[0]
        if t >= self.tenors[-1]:
            return self.zero_rates[-1]
        idx = bisect_right(self.tenors, t)
        t0, t1 = self.tenors[idx - 1], self.tenors[idx]
        r0, r1 = self.zero_rates[idx - 1], self.zero_rates[idx]
        w = (t - t0) / (t1 - t0)
        return r0 + w * (r1 - r0)

    def _interp_log_linear_df(self, t: float) -> float:
        if t <= self.tenors[0]:
            # Linear in ln(DF) from (0, 0) to (t_0, -r_0 * t_0) -> constant zero rate r_0
            return math.exp(-self.zero_rates[0] * t)
        if t >= self.tenors[-1]:
            return math.exp(-self.zero_rates[-1] * t)

        idx = bisect_right(self.tenors, t)
        t0, t1 = self.tenors[idx - 1], self.tenors[idx]
        ln_df0 = -self.zero_rates[idx - 1] * t0
        ln_df1 = -self.zero_rates[idx] * t1
        w = (t - t0) / (t1 - t0)
        return math.exp(ln_df0 + w * (ln_df1 - ln_df0))

    def _interp_linear_df(self, t: float) -> float:
        if t <= self.tenors[0]:
            df0 = math.exp(-self.zero_rates[0] * self.tenors[0])
            w = t / self.tenors[0]
            return 1.0 + w * (df0 - 1.0)
        if t >= self.tenors[-1]:
            return math.exp(-self.zero_rates[-1] * t)

        idx = bisect_right(self.tenors, t)
        t0, t1 = self.tenors[idx - 1], self.tenors[idx]
        df0 = math.exp(-self.zero_rates[idx - 1] * t0)
        df1 = math.exp(-self.zero_rates[idx] * t1)
        w = (t - t0) / (t1 - t0)
        return df0 + w * (df1 - df0)


def price_bond_from_curve(
    bond: Bond,
    settlement: date,
    curve: YieldCurve,
    method: InterpolationMethod | str = InterpolationMethod.LOG_LINEAR_DF,
    z_spread: float = 0.0,
    calendar: Calendar = DEFAULT_CALENDAR,
    schedule: CouponSchedule | None = None,
) -> CurvePriceResult:
    """Price a bond by discounting cash flows with curve zero rates plus optional Z-spread."""
    cfs, accrued = remaining_cash_flows(bond, settlement, calendar=calendar, schedule=schedule)
    terms: list[float] = []
    for cf in cfs:
        t = cf.year_time
        df = curve.discount_factor(t, method=method) * math.exp(-z_spread * t)
        terms.append(cf.total_amount * df)
    dirty = math.fsum(terms)
    clean = dirty - accrued
    return CurvePriceResult(
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        z_spread=z_spread,
    )


def solve_z_spread(
    bond: Bond,
    settlement: date,
    price: float,
    curve: YieldCurve,
    is_clean: bool = True,
    method: InterpolationMethod | str = InterpolationMethod.LOG_LINEAR_DF,
    tol: float = 1e-12,
    max_iter: int = 100,
    calendar: Calendar = DEFAULT_CALENDAR,
    schedule: CouponSchedule | None = None,
) -> float:
    """Solve for constant continuous Z-spread (in decimal, e.g. 0.015 = 150 bps) over `curve`."""
    if tol <= 0.0:
        raise ValueError(f"tol must be positive, got {tol}")

    cfs, accrued = remaining_cash_flows(bond, settlement, calendar=calendar, schedule=schedule)
    target_dirty = price + accrued if is_clean else price
    if target_dirty <= 0.0:
        raise ValueError(f"Target dirty price must be positive, got {target_dirty}")

    base_dfs = [curve.discount_factor(cf.year_time, method=method) for cf in cfs]
    times = [cf.year_time for cf in cfs]
    amounts = [cf.total_amount for cf in cfs]

    def pv_and_deriv(z: float) -> tuple[float, float]:
        p_terms: list[float] = []
        d_terms: list[float] = []
        for amt, df0, t in zip(amounts, base_dfs, times):
            pv = amt * df0 * math.exp(-z * t)
            p_terms.append(pv)
            d_terms.append(-t * pv)
        return math.fsum(p_terms), math.fsum(d_terms)

    lo = -0.5
    for _ in range(40):
        pv_lo, _ = pv_and_deriv(lo)
        if pv_lo >= target_dirty:
            break
        lo *= 2.0

    hi = 0.5
    for _ in range(40):
        pv_hi, _ = pv_and_deriv(hi)
        if pv_hi <= target_dirty:
            break
        hi *= 2.0

    z = 0.0 if lo < 0.0 < hi else 0.5 * (lo + hi)
    prev_step = hi - lo
    price_tol = 1e-13 * max(1.0, target_dirty)

    for _ in range(max_iter):
        pv, dpv = pv_and_deriv(z)
        diff = pv - target_dirty

        if diff == 0.0:
            return z
        if abs(diff) <= price_tol and (hi - lo) <= tol * 100.0:
            return z
        if (hi - lo) <= tol:
            return 0.5 * (lo + hi)

        if diff > 0.0:
            lo = z
        else:
            hi = z

        use_bisection = True
        z_new = z
        if dpv != 0.0:
            step = diff / dpv
            z_new = z - step
            if lo < z_new < hi and abs(step) < 0.9 * prev_step:
                use_bisection = False
                prev_step = abs(step)
                if abs(step) <= tol and abs(diff) <= price_tol * 100.0:
                    return z_new

        if use_bisection:
            z = 0.5 * (lo + hi)
            prev_step = hi - lo
        else:
            z = z_new

    return 0.5 * (lo + hi)
