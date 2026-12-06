"""Scalar-vs-vectorized parity, determinism, and batch yield-solver tests."""

from datetime import date, timedelta

import numpy as np
import pytest

from src.batch import (
    prepare_batch_arrays,
    price_batch_arrays,
    price_bonds_batch,
    price_cashflow_matrix,
    risk_batch_arrays,
    solve_yield_batch_arrays,
    synthetic_batch_inputs,
)
from src.calendar import BusinessDayConvention
from src.daycount import DayCountConvention
from src.instruments import Bond
from src.pricing import price_bond, remaining_cash_flows
from src.risk import compute_risk
from src.schedule import StubType
from src.yield_solver import solve_yield


def _build_varied_portfolio() -> tuple[list[Bond], list[date], list[float]]:
    specs = [
        # Regular semi-annual
        (Bond(100, 0.06, 2, date(2023, 1, 15), date(2030, 1, 15), DayCountConvention.ACT_ACT_ISDA), date(2024, 4, 10), 0.055),
        # Annual 30/360
        (Bond(1000, 0.045, 1, date(2022, 6, 30), date(2032, 6, 30), DayCountConvention.THIRTY_360), date(2024, 6, 30), 0.045),
        # Quarterly 30E/360 with negative yield
        (Bond(100, 0.02, 4, date(2024, 3, 31), date(2028, 3, 31), DayCountConvention.THIRTY_E_360), date(2024, 5, 1), -0.015),
        # Zero-coupon bond
        (Bond.zero_coupon(date(2024, 1, 15), date(2034, 1, 15), face=100.0, frequency=2), date(2024, 1, 15), 0.065),
        # Short front stub
        (Bond(100, 0.07, 2, date(2024, 3, 1), date(2027, 1, 15), DayCountConvention.ACT_365F, stub_type=StubType.SHORT_FRONT), date(2024, 4, 15), 0.06),
        # Long front stub
        (Bond(100, 0.07, 2, date(2024, 3, 1), date(2027, 1, 15), DayCountConvention.ACT_365F, stub_type=StubType.LONG_FRONT), date(2024, 4, 15), 0.0),
        # Short back stub
        (Bond(100, 0.05, 2, date(2024, 1, 15), date(2026, 10, 1), DayCountConvention.ACT_360, stub_type=StubType.SHORT_BACK), date(2024, 8, 1), 0.048),
        # Long back stub
        (Bond(100, 0.05, 2, date(2024, 1, 15), date(2026, 10, 1), DayCountConvention.ACT_360, stub_type=StubType.LONG_BACK), date(2026, 2, 1), 0.052),
        # Single period remaining (1 day before maturity)
        (Bond(100, 0.08, 2, date(2024, 1, 15), date(2026, 1, 15), DayCountConvention.ACT_ACT_ISDA), date(2026, 1, 14), 0.07),
        # Near-zero yield (tests Taylor expansion regime)
        (Bond(100, 0.05, 12, date(2024, 1, 15), date(2054, 1, 15), DayCountConvention.THIRTY_360), date(2024, 2, 20), 1e-7),
        # Exact zero yield
        (Bond(100, 0.05, 2, date(2024, 1, 15), date(2034, 1, 15), DayCountConvention.THIRTY_360), date(2024, 2, 20), 0.0),
        # Non-par redemption
        (Bond(100, 0.04, 2, date(2024, 1, 15), date(2029, 1, 15), DayCountConvention.ACT_ACT_ISDA, BusinessDayConvention.FOLLOWING, redemption=105.0), date(2024, 3, 15), 0.05),
    ]
    bonds = [s[0] for s in specs]
    settles = [s[1] for s in specs]
    yields = [s[2] for s in specs]
    return bonds, settles, yields


def test_scalar_vs_vectorized_exact_parity() -> None:
    bonds, settles, yields = _build_varied_portfolio()
    batch_res = price_bonds_batch(bonds, settles, yields)
    inputs = prepare_batch_arrays(bonds, settles)
    fast_clean, fast_dirty, fast_acc = price_batch_arrays(inputs, np.asarray(yields))

    for i, (bond, settle, y) in enumerate(zip(bonds, settles, yields)):
        scalar_p = price_bond(bond, settle, y)
        scalar_r = compute_risk(bond, settle, y)

        assert batch_res.clean_price[i] == pytest.approx(scalar_p.clean_price, rel=1e-12, abs=1e-11)
        assert batch_res.dirty_price[i] == pytest.approx(scalar_p.dirty_price, rel=1e-12, abs=1e-11)
        assert batch_res.accrued_interest[i] == pytest.approx(scalar_p.accrued_interest, rel=1e-13, abs=1e-12)
        assert fast_clean[i] == pytest.approx(scalar_p.clean_price, rel=1e-12, abs=1e-11)
        assert fast_dirty[i] == pytest.approx(scalar_p.dirty_price, rel=1e-12, abs=1e-11)
        assert fast_acc[i] == pytest.approx(scalar_p.accrued_interest, rel=1e-13, abs=1e-12)

        assert batch_res.macaulay_duration[i] == pytest.approx(scalar_r.macaulay_duration, rel=1e-11, abs=1e-11)
        assert batch_res.modified_duration[i] == pytest.approx(scalar_r.modified_duration, rel=1e-11, abs=1e-11)
        assert batch_res.convexity[i] == pytest.approx(scalar_r.convexity, rel=1e-10, abs=1e-10)
        assert batch_res.dv01[i] == pytest.approx(scalar_r.dv01, rel=1e-11, abs=1e-11)
        assert batch_res.yield_elasticity[i] == pytest.approx(scalar_r.yield_elasticity, rel=1e-11, abs=1e-11)


def test_batch_yield_solver_parity_with_scalar() -> None:
    bonds, settles, yields = _build_varied_portfolio()
    inputs = prepare_batch_arrays(bonds, settles)
    clean, _, _ = price_batch_arrays(inputs, np.asarray(yields))
    solved_batch = solve_yield_batch_arrays(inputs, clean, is_clean=True)

    for i, (bond, settle, y) in enumerate(zip(bonds, settles, yields)):
        y_scalar = solve_yield(bond, settle, float(clean[i]), is_clean=True)
        assert solved_batch[i] == pytest.approx(y, abs=1e-10)
        assert solved_batch[i] == pytest.approx(y_scalar, abs=1e-10)


def test_cashflow_matrix_parity() -> None:
    bonds, settles, yields = _build_varied_portfolio()
    cfs_list = [remaining_cash_flows(b, s) for b, s in zip(bonds, settles)]
    max_k = max(len(cfs) for cfs, _ in cfs_list)
    m = len(bonds)

    amounts = np.zeros((m, max_k), dtype=np.float64)
    times = np.zeros((m, max_k), dtype=np.float64)
    accrued = np.zeros(m, dtype=np.float64)
    freqs = np.array([b.frequency for b in bonds], dtype=np.float64)

    for i, (cfs, acc) in enumerate(cfs_list):
        accrued[i] = acc
        for j, cf in enumerate(cfs):
            amounts[i, j] = cf.total_amount
            times[i, j] = cf.period_time

    clean_mat, dirty_mat = price_cashflow_matrix(
        amounts, times, accrued, freqs, np.asarray(yields, dtype=np.float64)
    )
    for i, (b, s, y) in enumerate(zip(bonds, settles, yields)):
        p = price_bond(b, s, y)
        assert clean_mat[i] == pytest.approx(p.clean_price, rel=1e-13, abs=1e-12)
        assert dirty_mat[i] == pytest.approx(p.dirty_price, rel=1e-13, abs=1e-12)


def test_determinism_across_runs() -> None:
    inp1, y1 = synthetic_batch_inputs(1000, seed=123)
    inp2, y2 = synthetic_batch_inputs(1000, seed=123)
    res1 = risk_batch_arrays(inp1, y1)
    res2 = risk_batch_arrays(inp2, y2)
    assert np.array_equal(res1.clean_price, res2.clean_price)
    assert np.array_equal(res1.dirty_price, res2.dirty_price)
    assert np.array_equal(res1.convexity, res2.convexity)


def test_long_monthly_near_zero_yield_parity() -> None:
    b = Bond(100, 0.05, 12, date(2024, 1, 15), date(2074, 1, 15))
    s = date(2024, 2, 20)
    for y in (0.0, 1e-7, 1e-5, 0.0005, 0.001):
        sr = compute_risk(b, s, y)
        br = price_bonds_batch([b], [s], [y])
        assert br.clean_price[0] == pytest.approx(sr.clean_price, rel=1e-12, abs=1e-11)
        assert br.convexity[0] == pytest.approx(sr.convexity, rel=1e-7, abs=1e-7)

