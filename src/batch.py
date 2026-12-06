"""Vectorized NumPy batch pricing, risk, and yield-solving engine.

Design:
- Extracts deterministic term-sheet parameters from `Bond` objects using the
  reference `schedule` and `daycount` modules (`prepare_batch_arrays`), then
  executes O(1)-per-bond closed-form geometric cash-flow sums in pure `float64`
  NumPy arrays (`price_batch_arrays`, `risk_batch_arrays`, `solve_yield_batch_arrays`).
- Handles regular bonds, zero-coupon bonds, and front/back short/long stubs
  identically to the scalar reference engine (`src/pricing.py`).
- Uses a 6-term binomial Taylor expansion when `|y / f| < 1e-5` to avoid
  catastrophic cancellation near `u = 1` (zero yield).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from src.calendar import Calendar, DEFAULT_CALENDAR
from src.daycount import year_fraction
from src.instruments import Bond
from src.pricing import _current_period_accrual_fraction
from src.schedule import validate_settlement


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class BatchInputs:
    """Structure-of-arrays representation for vectorized bond pricing."""

    face: FloatArray
    coupon_rate: FloatArray
    frequency: FloatArray
    n_periods: IntArray
    w_first: FloatArray
    first_coupon: FloatArray
    reg_coupon: FloatArray
    last_coupon: FloatArray
    last_period_len: FloatArray
    redemption_amount: FloatArray
    accrued: FloatArray


@dataclass(frozen=True)
class BatchPriceRiskResult:
    """Vectorized batch output arrays."""

    clean_price: FloatArray
    dirty_price: FloatArray
    accrued_interest: FloatArray
    macaulay_duration: FloatArray
    modified_duration: FloatArray
    convexity: FloatArray
    dv01: FloatArray
    yield_elasticity: FloatArray


def prepare_batch_arrays(
    bonds: Sequence[Bond],
    settlements: Sequence[date] | date,
    calendar: Calendar = DEFAULT_CALENDAR,
) -> BatchInputs:
    """Convert a sequence of heterogeneous `Bond` objects into aligned NumPy arrays."""
    n = len(bonds)
    if isinstance(settlements, date):
        settle_list = [settlements] * n
    else:
        if len(settlements) != n:
            raise ValueError(f"Expected {n} settlement dates, got {len(settlements)}")
        settle_list = list(settlements)

    face = np.empty(n, dtype=np.float64)
    coupon_rate = np.empty(n, dtype=np.float64)
    frequency = np.empty(n, dtype=np.float64)
    n_periods = np.empty(n, dtype=np.int64)
    w_first = np.empty(n, dtype=np.float64)
    first_coupon = np.empty(n, dtype=np.float64)
    reg_coupon = np.empty(n, dtype=np.float64)
    last_coupon = np.empty(n, dtype=np.float64)
    last_period_len = np.empty(n, dtype=np.float64)
    redemption_amount = np.empty(n, dtype=np.float64)
    accrued = np.empty(n, dtype=np.float64)

    for i, (bond, settle) in enumerate(zip(bonds, settle_list)):
        validate_settlement(bond.issue, bond.maturity, settle)
        sched = bond.schedule(calendar)
        rem = [p for p in sched.periods if p.accrual_end > settle]
        if not rem:
            raise ValueError(f"Bond {i} has no remaining periods after {settle}")

        f = float(bond.frequency)
        first = rem[0]
        last = rem[-1]

        acc_frac = _current_period_accrual_fraction(
            first.accrual_start, first.accrual_end, settle, bond
        )
        first_yf = year_fraction(first.accrual_start, first.accrual_end, bond.day_count)
        first_len = first_yf * f if first.is_stub else 1.0
        w0 = (1.0 - acc_frac) * first_len

        reg_cpn = 0.0 if bond.is_zero_coupon else bond.face * (bond.coupon_rate / f)
        if bond.is_zero_coupon:
            c_first = 0.0
            c_last = 0.0
        else:
            c_first = bond.face * bond.coupon_rate * first_yf if first.is_stub else reg_cpn
            if last.is_stub:
                last_yf = year_fraction(last.accrual_start, last.accrual_end, bond.day_count)
                c_last = bond.face * bond.coupon_rate * last_yf
            else:
                c_last = reg_cpn

        if last.is_stub:
            last_yf = year_fraction(last.accrual_start, last.accrual_end, bond.day_count)
            l_len = last_yf * f
        else:
            l_len = 1.0

        acc_val = 0.0 if (bond.is_zero_coupon or settle <= first.accrual_start) else c_first * acc_frac

        face[i] = bond.face
        coupon_rate[i] = bond.coupon_rate
        frequency[i] = f
        n_periods[i] = len(rem)
        w_first[i] = w0
        first_coupon[i] = c_first
        reg_coupon[i] = reg_cpn
        last_coupon[i] = c_last
        last_period_len[i] = l_len
        redemption_amount[i] = bond.redemption_amount
        accrued[i] = acc_val

    return BatchInputs(
        face=face,
        coupon_rate=coupon_rate,
        frequency=frequency,
        n_periods=n_periods,
        w_first=w_first,
        first_coupon=first_coupon,
        reg_coupon=reg_coupon,
        last_coupon=last_coupon,
        last_period_len=last_period_len,
        redemption_amount=redemption_amount,
        accrued=accrued,
    )


def _geom_sums(
    m: IntArray,
    u: FloatArray,
    x: FloatArray,
    small_mask: NDArray[np.bool_],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute G0 = sum_{j=0}^{m-1} u^j, G1 = sum j*u^j, G2 = sum j*(j-1)*u^j safely."""
    mf = m.astype(np.float64)
    g0 = np.zeros_like(u)
    g1 = np.zeros_like(u)
    g2 = np.zeros_like(u)

    pos = m > 0
    if not np.any(pos):
        return g0, g1, g2

    reg = pos & (~small_mask)
    if np.any(reg):
        ur = u[reg]
        mr = mf[reg]
        d = 1.0 - ur
        um = np.power(ur, mr)
        um1 = um * ur
        um2 = um1 * ur

        g0_r = (1.0 - um) / d
        g1_r = (ur - mr * um + (mr - 1.0) * um1) / (d * d)
        g2_r = (
            2.0 * ur * ur
            - mr * (mr - 1.0) * um * d * d
            - 2.0 * mr * um1
            + 2.0 * (mr - 1.0) * um2
        ) / (d * d * d)

        g0[reg] = g0_r
        g1[reg] = g1_r
        g2[reg] = g2_r

    sml = pos & small_mask
    if np.any(sml):
        ms = mf[sml]
        xs = x[sml]
        # Binomial coefficients C(ms, 1..6)
        c1 = ms
        c2 = c1 * (ms - 1.0) / 2.0
        c3 = c2 * (ms - 2.0) / 3.0
        c4 = c3 * (ms - 3.0) / 4.0
        c5 = c4 * (ms - 4.0) / 5.0
        c6 = c5 * (ms - 5.0) / 6.0

        # C(ms + 1, k) = C(ms, k) + C(ms, k-1)
        cp2 = c2 + c1
        cp3 = c3 + c2
        cp4 = c4 + c3
        cp5 = c5 + c4
        cp6 = c6 + c5

        x2 = xs * xs
        x3 = x2 * xs
        x4 = x3 * xs
        x5 = x4 * xs

        g0[sml] = c1 - c2 * xs + c3 * x2 - c4 * x3 + c5 * x4 - c6 * x5

        # sum_{j=0}^{m-1} j * C(j, k) = (k+1)*C(m+1, k+2) - C(m, k+1)
        g1[sml] = (
            (1.0 * cp2 - c1)
            - (2.0 * cp3 - c2) * xs
            + (3.0 * cp4 - c3) * x2
            - (4.0 * cp5 - c4) * x3
            + (5.0 * cp6 - c5) * x4
        )

        # sum_{j=0}^{m-1} j*(j-1)*C(j,k) = (k+2)(k+1)C(m,k+3) + 2k(k+1)C(m,k+2) + k(k-1)C(m,k+1)
        g2[sml] = (
            (2.0 * c3)
            - (6.0 * c4 + 4.0 * c3) * xs
            + (12.0 * c5 + 12.0 * c4 + 2.0 * c3) * x2
            - (20.0 * c6 + 24.0 * c5 + 6.0 * c4) * x3
        )

    return g0, g1, g2


def risk_batch_arrays(inputs: BatchInputs, ytm: FloatArray | float) -> BatchPriceRiskResult:
    """Vectorized pricing and full risk metrics for `BatchInputs`."""
    y = np.asarray(ytm, dtype=np.float64)
    if y.ndim == 0:
        y = np.full(inputs.face.shape, float(y), dtype=np.float64)

    f = inputs.frequency
    r = y / f
    base = 1.0 + r
    if np.any(base <= 0.0):
        raise ValueError("All yields must satisfy y > -frequency")

    u = 1.0 / base
    x = r / base  # 1 - u
    small_mask = np.abs(r) < 1e-5

    n = inputs.n_periods
    w0 = inputs.w_first

    # Single-period bonds: n == 1
    single = n == 1
    multi = ~single

    dirty = np.zeros_like(u)
    mac_num = np.zeros_like(u)  # sum t_p * pv (divide by f * dirty for Macaulay)
    conv_num = np.zeros_like(u)  # sum t_p * (t_p + 1) * pv

    if np.any(single):
        u_s = u[single]
        t_s = w0[single]
        cf_s = inputs.first_coupon[single] + inputs.redemption_amount[single]
        pv_s = cf_s * np.power(u_s, t_s)
        dirty[single] = pv_s
        mac_num[single] = t_s * pv_s
        conv_num[single] = t_s * (t_s + 1.0) * pv_s

    if np.any(multi):
        u_m = u[multi]
        x_m = x[multi]
        sml_m = small_mask[multi]
        n_m = n[multi]
        w_m = w0[multi]

        # First cash flow at t = w0
        pv_first = inputs.first_coupon[multi] * np.power(u_m, w_m)
        mac_first = w_m * pv_first
        conv_first = w_m * (w_m + 1.0) * pv_first

        # Middle regular cash flows: j = 0 .. m-1 at t = a + j where a = w0 + 1, m = n - 2
        m_mid = np.maximum(n_m - 2, 0)
        a = w_m + 1.0
        g0, g1, g2 = _geom_sums(m_mid, u_m, x_m, sml_m)
        scale_mid = inputs.reg_coupon[multi] * np.power(u_m, a)
        pv_mid = scale_mid * g0
        mac_mid = scale_mid * (a * g0 + g1)
        conv_mid = scale_mid * (a * (a + 1.0) * g0 + 2.0 * (a + 1.0) * g1 + g2)

        # Final cash flow at t_last = w0 + (n - 2) + last_period_len
        t_last = w_m + (n_m.astype(np.float64) - 2.0) + inputs.last_period_len[multi]
        cf_last = inputs.last_coupon[multi] + inputs.redemption_amount[multi]
        pv_last = cf_last * np.power(u_m, t_last)
        mac_last = t_last * pv_last
        conv_last = t_last * (t_last + 1.0) * pv_last

        dirty[multi] = pv_first + pv_mid + pv_last
        mac_num[multi] = mac_first + mac_mid + mac_last
        conv_num[multi] = conv_first + conv_mid + conv_last

    clean = dirty - inputs.accrued
    macaulay = mac_num / (dirty * f)
    modified = macaulay * u
    convexity = conv_num / (dirty * f * f * base * base)
    dv01 = modified * dirty * 1e-4
    yield_elasticity = np.where(y == 0.0, 0.0, -y * modified)

    return BatchPriceRiskResult(
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=inputs.accrued,
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=dv01,
        yield_elasticity=yield_elasticity,
    )


def price_batch_arrays(inputs: BatchInputs, ytm: FloatArray | float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Fast vectorized clean, dirty, and accrued pricing without risk aggregations."""
    y = np.asarray(ytm, dtype=np.float64)
    if y.ndim == 0:
        y = np.full(inputs.face.shape, float(y), dtype=np.float64)

    f = inputs.frequency
    r = y / f
    base = 1.0 + r
    if np.any(base <= 0.0):
        raise ValueError("All yields must satisfy y > -frequency")

    u = 1.0 / base
    x = r / base
    small_mask = np.abs(r) < 1e-5
    n = inputs.n_periods
    w0 = inputs.w_first

    dirty = np.zeros_like(u)
    single = n == 1
    multi = ~single

    if np.any(single):
        cf_s = inputs.first_coupon[single] + inputs.redemption_amount[single]
        dirty[single] = cf_s * np.power(u[single], w0[single])

    if np.any(multi):
        u_m = u[multi]
        n_m = n[multi]
        w_m = w0[multi]
        pv_first = inputs.first_coupon[multi] * np.power(u_m, w_m)

        m_mid = np.maximum(n_m - 2, 0)
        a = w_m + 1.0
        # Compute only G0
        g0 = np.zeros_like(u_m)
        pos = m_mid > 0
        reg = pos & (~small_mask[multi])
        if np.any(reg):
            ur = u_m[reg]
            mr = m_mid[reg].astype(np.float64)
            g0[reg] = (1.0 - np.power(ur, mr)) / (1.0 - ur)
        sml = pos & small_mask[multi]
        if np.any(sml):
            ms = m_mid[sml].astype(np.float64)
            xs = x[multi][sml]
            c1 = ms
            c2 = c1 * (ms - 1.0) / 2.0
            c3 = c2 * (ms - 2.0) / 3.0
            c4 = c3 * (ms - 3.0) / 4.0
            c5 = c4 * (ms - 4.0) / 5.0
            c6 = c5 * (ms - 5.0) / 6.0
            x2 = xs * xs
            x3 = x2 * xs
            x4 = x3 * xs
            x5 = x4 * xs
            g0[sml] = c1 - c2 * xs + c3 * x2 - c4 * x3 + c5 * x4 - c6 * x5

        pv_mid = inputs.reg_coupon[multi] * np.power(u_m, a) * g0
        t_last = w_m + (n_m.astype(np.float64) - 2.0) + inputs.last_period_len[multi]
        cf_last = inputs.last_coupon[multi] + inputs.redemption_amount[multi]
        pv_last = cf_last * np.power(u_m, t_last)
        dirty[multi] = pv_first + pv_mid + pv_last

    clean = dirty - inputs.accrued
    return clean, dirty, inputs.accrued


def _dirty_and_deriv_arrays(inputs: BatchInputs, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Vectorized dirty price and d(dirty)/dy for batch yield solving."""
    f = inputs.frequency
    r = y / f
    base = 1.0 + r
    u = 1.0 / base
    x = r / base
    small_mask = np.abs(r) < 1e-5
    n = inputs.n_periods
    w0 = inputs.w_first

    dirty = np.zeros_like(u)
    mac_num = np.zeros_like(u)
    single = n == 1
    multi = ~single

    if np.any(single):
        cf_s = inputs.first_coupon[single] + inputs.redemption_amount[single]
        t_s = w0[single]
        pv_s = cf_s * np.power(u[single], t_s)
        dirty[single] = pv_s
        mac_num[single] = t_s * pv_s

    if np.any(multi):
        u_m = u[multi]
        x_m = x[multi]
        sml_m = small_mask[multi]
        n_m = n[multi]
        w_m = w0[multi]

        pv_first = inputs.first_coupon[multi] * np.power(u_m, w_m)
        mac_first = w_m * pv_first

        m_mid = np.maximum(n_m - 2, 0)
        a = w_m + 1.0
        g0, g1, _ = _geom_sums(m_mid, u_m, x_m, sml_m)
        scale_mid = inputs.reg_coupon[multi] * np.power(u_m, a)
        pv_mid = scale_mid * g0
        mac_mid = scale_mid * (a * g0 + g1)

        t_last = w_m + (n_m.astype(np.float64) - 2.0) + inputs.last_period_len[multi]
        cf_last = inputs.last_coupon[multi] + inputs.redemption_amount[multi]
        pv_last = cf_last * np.power(u_m, t_last)
        mac_last = t_last * pv_last

        dirty[multi] = pv_first + pv_mid + pv_last
        mac_num[multi] = mac_first + mac_mid + mac_last

    dpv_dy = -mac_num * u / f
    return dirty, dpv_dy


def _slice_inputs(inputs: BatchInputs, mask: NDArray[np.bool_]) -> BatchInputs:
    """Slice `BatchInputs` to the subset of active indices."""
    return BatchInputs(
        face=inputs.face[mask],
        coupon_rate=inputs.coupon_rate[mask],
        frequency=inputs.frequency[mask],
        n_periods=inputs.n_periods[mask],
        w_first=inputs.w_first[mask],
        first_coupon=inputs.first_coupon[mask],
        reg_coupon=inputs.reg_coupon[mask],
        last_coupon=inputs.last_coupon[mask],
        last_period_len=inputs.last_period_len[mask],
        redemption_amount=inputs.redemption_amount[mask],
        accrued=inputs.accrued[mask],
    )


def solve_yield_batch_arrays(
    inputs: BatchInputs,
    prices: FloatArray,
    is_clean: bool = True,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> FloatArray:
    """Vectorized safeguarded Newton-Raphson yield solver with bisection fallback."""
    target_dirty = prices + inputs.accrued if is_clean else prices.astype(np.float64)
    if np.any(target_dirty <= 0.0):
        raise ValueError("All target dirty prices must be positive")

    f = inputs.frequency
    lo = np.maximum(-f + 1e-9, -0.5 * f)
    for _ in range(40):
        pv_lo, _ = _dirty_and_deriv_arrays(inputs, lo)
        need = pv_lo < target_dirty
        if not np.any(need):
            break
        lo[need] = -f[need] + 0.5 * (lo[need] + f[need])

    hi = np.maximum(0.5, inputs.coupon_rate + 0.25)
    for _ in range(40):
        pv_hi, _ = _dirty_and_deriv_arrays(inputs, hi)
        need = pv_hi > target_dirty
        if not np.any(need):
            break
        hi[need] *= 2.0

    y = np.where((inputs.coupon_rate > lo) & (inputs.coupon_rate < hi), inputs.coupon_rate, 0.5 * (lo + hi))
    price_tol = 1e-13 * np.maximum(1.0, target_dirty)
    active_idx = np.arange(len(y))
    act_inputs = inputs
    act_target = target_dirty
    act_ptol = price_tol
    act_lo = lo
    act_hi = hi
    act_y = y.copy()

    for _ in range(max_iter):
        if len(active_idx) == 0:
            break

        pv, dpv = _dirty_and_deriv_arrays(act_inputs, act_y)
        diff = pv - act_target

        bracket_done = (diff == 0.0) | ((act_hi - act_lo) <= tol)
        act_hi = np.where(diff < 0.0, act_y, act_hi)
        act_lo = np.where(diff > 0.0, act_y, act_lo)

        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.where(dpv != 0.0, diff / dpv, np.inf)
            y_new = act_y - step

        valid_newton = (y_new > act_lo) & (y_new < act_hi)
        newton_done = valid_newton & (np.abs(step) <= tol) & (np.abs(diff) <= act_ptol * 100.0)

        done_now = bracket_done | newton_done
        y_next = np.where(
            bracket_done,
            np.where(diff == 0.0, act_y, 0.5 * (act_lo + act_hi)),
            np.where(valid_newton, y_new, 0.5 * (act_lo + act_hi)),
        )

        # Write converged values back into output array
        if np.any(done_now):
            y[active_idx[done_now]] = y_next[done_now]

        keep = ~done_now
        if not np.any(keep):
            break

        # Compact active working set once fewer than 60% remain active
        if int(np.count_nonzero(keep)) < int(0.6 * len(keep)):
            active_idx = active_idx[keep]
            act_inputs = _slice_inputs(act_inputs, keep)
            act_target = act_target[keep]
            act_ptol = act_ptol[keep]
            act_lo = act_lo[keep]
            act_hi = act_hi[keep]
            act_y = y_next[keep]
        else:
            act_y = y_next
    else:
        y[active_idx] = act_y

    return y


def price_bonds_batch(
    bonds: Sequence[Bond],
    settlements: Sequence[date] | date,
    yields: Sequence[float] | FloatArray | float,
    calendar: Calendar = DEFAULT_CALENDAR,
) -> BatchPriceRiskResult:
    """High-level batch API pricing heterogeneous `Bond` objects via NumPy."""
    inputs = prepare_batch_arrays(bonds, settlements, calendar=calendar)
    y_arr = np.asarray(yields, dtype=np.float64)
    return risk_batch_arrays(inputs, y_arr)


def price_cashflow_matrix(
    amounts: FloatArray,
    period_times: FloatArray,
    accrued: FloatArray,
    frequency: FloatArray,
    ytm: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Vectorized pricing for an arbitrary `(M, K)` cash-flow matrix."""
    base = (1.0 + ytm / frequency)[:, None]
    if np.any(base <= 0.0):
        raise ValueError("All yields must satisfy y > -frequency")
    dfs = np.power(base, -period_times)
    dirty = np.sum(amounts * dfs, axis=1)
    clean = dirty - accrued
    return clean, dirty


def synthetic_batch_inputs(n: int, seed: int = 42) -> tuple[BatchInputs, FloatArray]:
    """Generate `n` deterministic synthetic bonds and yields for benchmarking."""
    rng = np.random.default_rng(seed)
    freqs = rng.choice(np.array([1.0, 2.0, 4.0, 12.0]), size=n)
    years = rng.integers(1, 31, size=n)
    n_periods = (years * freqs).astype(np.int64)
    face = np.full(n, 100.0, dtype=np.float64)
    coupon_rate = rng.uniform(0.0, 0.10, size=n)
    w_first = rng.uniform(0.05, 1.0, size=n)
    reg_cpn = face * (coupon_rate / freqs)
    accrued = reg_cpn * (1.0 - w_first)
    ytm = rng.uniform(-0.02, 0.12, size=n)

    inputs = BatchInputs(
        face=face,
        coupon_rate=coupon_rate,
        frequency=freqs,
        n_periods=n_periods,
        w_first=w_first,
        first_coupon=reg_cpn.copy(),
        reg_coupon=reg_cpn,
        last_coupon=reg_cpn.copy(),
        last_period_len=np.ones(n, dtype=np.float64),
        redemption_amount=face.copy(),
        accrued=accrued,
    )
    return inputs, ytm
