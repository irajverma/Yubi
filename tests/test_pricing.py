"""Unit, edge-case, and invariant tests for bond pricing and yield solving."""

from datetime import date, timedelta

import pytest
from hypothesis import given, settings, strategies as st

from src.calendar import BusinessDayConvention
from src.daycount import DayCountConvention
from src.instruments import Bond
from src.pricing import accrued_interest, price_bond, remaining_cash_flows
from src.yield_solver import solve_yield


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("dc", list(DayCountConvention))
def test_par_bond_on_coupon_date_is_100(freq: int, dc: DayCountConvention) -> None:
    bond = Bond(
        face=100.0,
        coupon_rate=0.06,
        frequency=freq,
        issue=date(2024, 1, 15),
        maturity=date(2029, 1, 15),
        day_count=dc,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    # Settlement on issue date and an intermediate coupon date
    for settle in (date(2024, 1, 15), date(2025, 1, 15)):
        res = price_bond(bond, settle, ytm=0.06)
        assert res.accrued_interest == 0.0
        assert res.clean_price == pytest.approx(100.0, abs=1e-12)
        assert res.dirty_price == pytest.approx(100.0, abs=1e-12)


@pytest.mark.parametrize("freq", [1, 2, 4])
@pytest.mark.parametrize("y", [-0.02, 0.0, 0.05, 0.12])
def test_zero_coupon_closed_form(freq: int, y: float) -> None:
    years = 5
    bond = Bond.zero_coupon(
        issue=date(2024, 1, 15),
        maturity=date(2029, 1, 15),
        face=1000.0,
        frequency=freq,
    )
    n = years * freq
    expected = 1000.0 / ((1.0 + y / freq) ** n)
    res = price_bond(bond, date(2024, 1, 15), ytm=y)
    assert res.accrued_interest == 0.0
    assert res.clean_price == pytest.approx(expected, rel=1e-13, abs=1e-12)
    assert res.dirty_price == pytest.approx(expected, rel=1e-13, abs=1e-12)


def test_first_last_period_and_settlement_one_day_before_maturity() -> None:
    bond = Bond(
        face=100.0,
        coupon_rate=0.08,
        frequency=2,
        issue=date(2024, 1, 15),
        maturity=date(2026, 1, 15),
        day_count=DayCountConvention.ACT_ACT_ISDA,
    )
    # First coupon period
    res_first = price_bond(bond, date(2024, 4, 15), ytm=0.06)
    assert 0.0 < res_first.accrued_interest < 4.0
    assert res_first.dirty_price == pytest.approx(res_first.clean_price + res_first.accrued_interest, abs=1e-13)

    # Last period: 1 day before maturity
    res_last = price_bond(bond, date(2026, 1, 14), ytm=0.06)
    assert res_last.periods_remaining == 1
    assert 3.9 < res_last.accrued_interest < 4.0
    assert res_last.dirty_price == pytest.approx(res_last.clean_price + res_last.accrued_interest, abs=1e-13)
    solved_y = solve_yield(bond, date(2026, 1, 14), res_last.clean_price)
    assert solved_y == pytest.approx(0.06, abs=1e-10)


def test_negative_zero_and_extreme_yields_and_50y_bond() -> None:
    long_bond = Bond(
        face=100.0,
        coupon_rate=0.045,
        frequency=2,
        issue=date(2024, 1, 15),
        maturity=date(2074, 1, 15),
        day_count=DayCountConvention.THIRTY_360,
    )
    for y in (-0.03, 0.0, 0.045, 0.25):
        px = price_bond(long_bond, date(2024, 3, 20), ytm=y)
        y_back = solve_yield(long_bond, date(2024, 3, 20), px.clean_price)
        assert y_back == pytest.approx(y, abs=1e-10)

    # Tiny and huge target prices
    y_tiny = solve_yield(long_bond, date(2024, 3, 20), 1.0)
    assert price_bond(long_bond, date(2024, 3, 20), y_tiny).clean_price == pytest.approx(1.0, abs=1e-9)

    y_huge = solve_yield(long_bond, date(2024, 3, 20), 5000.0)
    assert price_bond(long_bond, date(2024, 3, 20), y_huge).clean_price == pytest.approx(5000.0, abs=1e-8)


def test_pricing_error_cases() -> None:
    bond = Bond(
        face=100.0,
        coupon_rate=0.05,
        frequency=2,
        issue=date(2020, 1, 15),
        maturity=date(2025, 1, 15),
    )
    with pytest.raises(ValueError, match="matured"):
        price_bond(bond, date(2025, 1, 15), 0.05)
    with pytest.raises(ValueError, match="exceed -frequency"):
        price_bond(bond, date(2024, 1, 15), -2.0)
    with pytest.raises(ValueError, match="positive"):
        solve_yield(bond, date(2024, 1, 15), -10.0, is_clean=False)


@settings(max_examples=80)
@given(
    coupon=st.floats(min_value=0.0, max_value=0.15, allow_nan=False, allow_infinity=False),
    freq=st.sampled_from([1, 2, 4]),
    dc=st.sampled_from(list(DayCountConvention)),
    settle_offset=st.integers(min_value=0, max_value=1400),
    y=st.floats(min_value=-0.05, max_value=0.25, allow_nan=False, allow_infinity=False),
)
def test_pricing_and_yield_roundtrip_invariants(
    coupon: float,
    freq: int,
    dc: DayCountConvention,
    settle_offset: int,
    y: float,
) -> None:
    issue = date(2022, 3, 15)
    maturity = date(2027, 9, 30)  # Includes stub
    settlement = issue + timedelta(days=settle_offset)
    bond = Bond(
        face=100.0,
        coupon_rate=coupon,
        frequency=freq,
        issue=issue,
        maturity=maturity,
        day_count=dc,
    )
    res = price_bond(bond, settlement, y)
    cfs, acc = remaining_cash_flows(bond, settlement)

    # Dirty = clean + accrued
    assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-12)
    assert res.accrued_interest == pytest.approx(acc, abs=1e-13)

    # Accrued bounded by one period coupon (allowing stub up to long/regular)
    max_cpn = max((cf.coupon_amount for cf in cfs), default=0.0)
    assert 0.0 <= res.accrued_interest <= max_cpn + 1e-12

    # Sum of discounted cash flows == dirty price
    dcf_sum = sum(cf.total_amount / ((1.0 + y / freq) ** cf.period_time) for cf in cfs)
    assert res.dirty_price == pytest.approx(dcf_sum, rel=1e-12, abs=1e-12)

    # Strictly decreasing in yield
    res_higher = price_bond(bond, settlement, y + 0.005)
    assert res_higher.dirty_price < res.dirty_price

    # Round-trip yield(price(y)) == y within 1e-10
    y_solved = solve_yield(bond, settlement, res.clean_price, is_clean=True)
    assert y_solved == pytest.approx(y, abs=1e-10)
