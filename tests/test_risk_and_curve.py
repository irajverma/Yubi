"""Unit and invariant tests for risk metrics, yield elasticity, curves, and Z-spread."""

from datetime import date
import math

import pytest
from hypothesis import given, settings, strategies as st

from src.daycount import DayCountConvention
from src.instruments import Bond
from src.market_data import (
    InterpolationMethod,
    YieldCurve,
    price_bond_from_curve,
    solve_z_spread,
)
from src.pricing import price_bond
from src.risk import compute_risk, price_yield_curve, yield_shock_sensitivity


@pytest.mark.parametrize("y", [-0.02, 0.0, 0.04, 0.09])
def test_duration_and_convexity_finite_difference(y: float) -> None:
    bond = Bond(
        face=100.0,
        coupon_rate=0.05,
        frequency=2,
        issue=date(2023, 1, 15),
        maturity=date(2033, 1, 15),
        day_count=DayCountConvention.ACT_ACT_ISDA,
    )
    settle = date(2024, 4, 10)
    metrics = compute_risk(bond, settle, y)

    h = 1e-6
    p_up = price_bond(bond, settle, y + h).dirty_price
    p_dn = price_bond(bond, settle, y - h).dirty_price
    p_0 = metrics.dirty_price

    fd_mod_dur = -(p_up - p_dn) / (2.0 * h * p_0)
    fd_conv = (p_up - 2.0 * p_0 + p_dn) / (h * h * p_0)

    assert metrics.modified_duration == pytest.approx(fd_mod_dur, rel=1e-7, abs=1e-7)
    assert metrics.convexity == pytest.approx(fd_conv, rel=1e-4, abs=1e-4)
    assert metrics.convexity >= 0.0
    assert metrics.dv01 == pytest.approx(metrics.modified_duration * p_0 * 1e-4, rel=1e-12)


def test_yield_elasticity_and_shock_curve() -> None:
    bond = Bond(
        face=100.0,
        coupon_rate=0.06,
        frequency=2,
        issue=date(2024, 1, 15),
        maturity=date(2034, 1, 15),
    )
    settle = date(2024, 7, 15)
    base_y = 0.05
    m = compute_risk(bond, settle, base_y)
    assert m.yield_elasticity == pytest.approx(-base_y * m.modified_duration, rel=1e-12)

    shocks = yield_shock_sensitivity(bond, settle, base_y, shock_bps_list=[-1.0, 1.0])
    for sp in shocks:
        assert sp.arc_elasticity is not None
        assert sp.arc_elasticity == pytest.approx(m.yield_elasticity, rel=1e-3)

    # Zero base yield -> point elasticity is 0.0, arc elasticity is None
    m0 = compute_risk(bond, settle, 0.0)
    assert m0.yield_elasticity == 0.0
    assert yield_shock_sensitivity(bond, settle, 0.0, shock_bps_list=[10.0])[0].arc_elasticity is None

    curve_pts = price_yield_curve(bond, settle, [0.02, 0.04, 0.06, 0.08])
    assert [p.clean_price for p in curve_pts] == sorted(
        [p.clean_price for p in curve_pts], reverse=True
    )


def test_yield_curve_interpolation_and_z_spread() -> None:
    curve = YieldCurve(
        tenors=(0.5, 1.0, 2.0, 5.0, 10.0),
        zero_rates=(0.04, 0.042, 0.045, 0.048, 0.051),
    )
    # Exact node check
    for t, r in zip(curve.tenors, curve.zero_rates):
        for method in InterpolationMethod:
            assert curve.discount_factor(t, method) == pytest.approx(math.exp(-r * t), rel=1e-13)
            assert curve.zero_rate(t, method) == pytest.approx(r, rel=1e-13)

    bond = Bond(
        face=100.0,
        coupon_rate=0.055,
        frequency=2,
        issue=date(2024, 1, 15),
        maturity=date(2031, 1, 15),
    )
    settle = date(2024, 4, 1)

    for method in InterpolationMethod:
        # Price with known Z-spread = +125 bps, then recover Z-spread
        priced = price_bond_from_curve(bond, settle, curve, method=method, z_spread=0.0125)
        solved_z = solve_z_spread(bond, settle, priced.clean_price, curve, method=method)
        assert solved_z == pytest.approx(0.0125, abs=1e-11)

        # Negative Z-spread
        priced_neg = price_bond_from_curve(bond, settle, curve, method=method, z_spread=-0.0075)
        solved_z_neg = solve_z_spread(bond, settle, priced_neg.clean_price, curve, method=method)
        assert solved_z_neg == pytest.approx(-0.0075, abs=1e-11)


@settings(max_examples=50)
@given(
    coupon=st.floats(min_value=0.0, max_value=0.12, allow_nan=False, allow_infinity=False),
    freq=st.sampled_from([1, 2, 4]),
    y=st.floats(min_value=-0.03, max_value=0.20, allow_nan=False, allow_infinity=False),
)
def test_convexity_non_negative_and_duration_positive(
    coupon: float, freq: int, y: float
) -> None:
    bond = Bond(
        face=100.0,
        coupon_rate=coupon,
        frequency=freq,
        issue=date(2024, 1, 15),
        maturity=date(2030, 1, 15),
    )
    m = compute_risk(bond, date(2024, 3, 1), y)
    assert m.macaulay_duration > 0.0
    assert m.modified_duration > 0.0
    assert m.convexity >= 0.0
    assert m.dv01 > 0.0
