"""Unit, edge-case, and property tests for coupon schedules and Bond instruments."""

from datetime import date, timedelta

import pytest
from hypothesis import given, strategies as st

from src.calendar import BusinessDayConvention, Calendar
from src.instruments import Bond
from src.schedule import (
    StubType,
    compute_settlement_date,
    generate_schedule,
    validate_settlement,
)


def test_regular_semi_annual_schedule() -> None:
    sched = generate_schedule(
        issue=date(2024, 1, 15),
        maturity=date(2026, 1, 15),
        frequency=2,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    assert sched.unadjusted_dates == (
        date(2024, 1, 15),
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2026, 1, 15),
    )
    assert len(sched.periods) == 4
    assert all(not p.is_stub for p in sched.periods)


def test_short_and_long_front_stubs() -> None:
    # Issue 2024-03-01, maturity 2026-01-15, semi-annual backward -> 2024-07-15, 2025-01-15, 2025-07-15, 2026-01-15
    short_sched = generate_schedule(
        issue=date(2024, 3, 1),
        maturity=date(2026, 1, 15),
        frequency=2,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        stub_type=StubType.SHORT_FRONT,
    )
    assert short_sched.unadjusted_dates == (
        date(2024, 3, 1),
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2026, 1, 15),
    )
    assert short_sched.periods[0].is_stub
    assert all(not p.is_stub for p in short_sched.periods[1:])

    long_sched = generate_schedule(
        issue=date(2024, 3, 1),
        maturity=date(2026, 1, 15),
        frequency=2,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        stub_type=StubType.LONG_FRONT,
    )
    assert long_sched.unadjusted_dates == (
        date(2024, 3, 1),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2026, 1, 15),
    )
    assert long_sched.periods[0].is_stub


def test_short_and_long_back_stubs() -> None:
    short_back = generate_schedule(
        issue=date(2024, 1, 15),
        maturity=date(2025, 10, 1),
        frequency=2,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        stub_type=StubType.SHORT_BACK,
    )
    assert short_back.unadjusted_dates == (
        date(2024, 1, 15),
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2025, 10, 1),
    )
    assert short_back.periods[-1].is_stub

    long_back = generate_schedule(
        issue=date(2024, 1, 15),
        maturity=date(2025, 10, 1),
        frequency=2,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        stub_type=StubType.LONG_BACK,
    )
    assert long_back.unadjusted_dates == (
        date(2024, 1, 15),
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 10, 1),
    )
    assert long_back.periods[-1].is_stub


def test_eom_rule_leap_and_non_leap() -> None:
    # Maturity on 2024-02-29 (EOM) -> 6m back is 2023-08-31 with EOM, 2023-08-29 without EOM
    sched_eom = generate_schedule(
        issue=date(2023, 2, 28),
        maturity=date(2024, 2, 29),
        frequency=2,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        eom_rule=True,
    )
    assert sched_eom.unadjusted_dates == (
        date(2023, 2, 28),
        date(2023, 8, 31),
        date(2024, 2, 29),
    )

    sched_no_eom = generate_schedule(
        issue=date(2023, 2, 28),
        maturity=date(2024, 2, 29),
        frequency=2,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        eom_rule=False,
    )
    assert sched_no_eom.unadjusted_dates == (
        date(2023, 2, 28),
        date(2023, 8, 29),
        date(2024, 2, 29),
    )


def test_settlement_date_and_validation() -> None:
    # Friday 2025-03-14 + 2 business days = Tuesday 2025-03-18
    assert compute_settlement_date(date(2025, 3, 14), settle_days=2) == date(2025, 3, 18)

    with pytest.raises(ValueError, match="matured"):
        validate_settlement(date(2020, 1, 1), date(2025, 1, 1), date(2025, 1, 1))
    with pytest.raises(ValueError, match="before issue"):
        validate_settlement(date(2020, 1, 2), date(2025, 1, 1), date(2020, 1, 1))


def test_bond_model_validation() -> None:
    z = Bond.zero_coupon(issue=date(2024, 1, 1), maturity=date(2029, 1, 1), frequency=2)
    assert z.is_zero_coupon
    assert z.redemption_amount == 100.0

    z0 = Bond(face=1000, coupon_rate=0.0, frequency=0, issue=date(2024, 1, 1), maturity=date(2029, 1, 1))
    assert z0.frequency == 1
    assert z0.redemption_amount == 1000.0

    with pytest.raises(ValueError, match="face"):
        Bond(face=-100, coupon_rate=0.05, frequency=2, issue=date(2024, 1, 1), maturity=date(2029, 1, 1))
    with pytest.raises(ValueError, match="frequency=0"):
        Bond(face=100, coupon_rate=0.05, frequency=0, issue=date(2024, 1, 1), maturity=date(2029, 1, 1))


@given(
    issue=st.dates(min_value=date(2005, 1, 1), max_value=date(2025, 1, 1)),
    tenor_days=st.integers(min_value=60, max_value=3650),
    freq=st.sampled_from([1, 2, 4, 12]),
    bdc=st.sampled_from(
        [
            BusinessDayConvention.FOLLOWING,
            BusinessDayConvention.MODIFIED_FOLLOWING,
            BusinessDayConvention.PRECEDING,
        ]
    ),
    stub=st.sampled_from(list(StubType)),
)
def test_schedule_invariants(
    issue: date,
    tenor_days: int,
    freq: int,
    bdc: BusinessDayConvention,
    stub: StubType,
) -> None:
    maturity = issue + timedelta(days=tenor_days)
    cal = Calendar()
    sched = generate_schedule(
        issue=issue,
        maturity=maturity,
        frequency=freq,
        business_day_convention=bdc,
        calendar=cal,
        stub_type=stub,
    )
    unadj = sched.unadjusted_dates
    pays = sched.payment_dates

    # Strictly increasing unadjusted dates
    assert len(unadj) >= 2
    assert unadj[0] == issue
    assert unadj[-1] == maturity
    assert all(unadj[i] < unadj[i + 1] for i in range(len(unadj) - 1))

    # Payment dates align with adjusted maturity, never fall on weekends, and no coupon after maturity
    adj_maturity = cal.adjust(maturity, bdc)
    assert pays[-1] == adj_maturity
    assert all(cal.is_business_day(d) for d in pays)
    assert all(d <= adj_maturity for d in pays)
    assert all(pays[i] <= pays[i + 1] for i in range(len(pays) - 1))
