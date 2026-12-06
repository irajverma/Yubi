"""Fixed-income instrument models and term-sheet validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from src.calendar import BusinessDayConvention, Calendar, DEFAULT_CALENDAR
from src.daycount import DayCountConvention
from src.schedule import CouponSchedule, StubType, generate_schedule


@dataclass(frozen=True)
class Bond:
    """Fixed-rate or zero-coupon bullet bond term sheet.

    Conventions:
    - `face`: Par notional amount (default 100.0).
    - `coupon_rate`: Annual nominal coupon rate as a decimal (e.g. 0.06 for 6%).
    - `frequency`: Coupon / compounding periods per year (1, 2, 4, or 12).
      For zero-coupon bonds, set `coupon_rate=0.0` (or pass `frequency=0`, which
      is normalized to annual compounding `compounding_frequency=1` with zero coupons).
    - `redemption`: Redemption price per 100 face value (default 100.0 for par redemption).
    """

    face: float
    coupon_rate: float
    frequency: int
    issue: date
    maturity: date
    day_count: DayCountConvention | str = DayCountConvention.ACT_ACT_ISDA
    business_day_convention: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING
    redemption: float = 100.0
    eom_rule: bool = True
    stub_type: StubType = StubType.SHORT_FRONT
    bond_id: str = ""

    def __post_init__(self) -> None:
        if self.face <= 0.0:
            raise ValueError(f"face must be positive, got {self.face}")
        if self.coupon_rate < 0.0:
            raise ValueError(f"coupon_rate cannot be negative, got {self.coupon_rate}")
        if self.redemption <= 0.0:
            raise ValueError(f"redemption must be positive, got {self.redemption}")
        if self.maturity <= self.issue:
            raise ValueError(f"maturity ({self.maturity}) must be strictly after issue ({self.issue})")

        if self.frequency == 0:
            if self.coupon_rate != 0.0:
                raise ValueError("frequency=0 is only valid for zero-coupon bonds (coupon_rate == 0.0)")
            object.__setattr__(self, "frequency", 1)
        elif self.frequency not in (1, 2, 4, 12):
            raise ValueError(f"frequency must be 1, 2, 4, 12 (or 0 for zero-coupon), got {self.frequency}")

        if not isinstance(self.day_count, DayCountConvention):
            object.__setattr__(self, "day_count", DayCountConvention.parse(self.day_count))
        if not isinstance(self.business_day_convention, BusinessDayConvention):
            object.__setattr__(
                self,
                "business_day_convention",
                BusinessDayConvention.parse(self.business_day_convention),
            )
        if not isinstance(self.stub_type, StubType):
            object.__setattr__(self, "stub_type", StubType(self.stub_type))

    @classmethod
    def zero_coupon(
        cls,
        issue: date,
        maturity: date,
        face: float = 100.0,
        frequency: int = 2,
        day_count: DayCountConvention | str = DayCountConvention.ACT_ACT_ISDA,
        business_day_convention: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING,
        redemption: float = 100.0,
        bond_id: str = "",
    ) -> "Bond":
        """Convenience constructor for a zero-coupon bond."""
        return cls(
            face=face,
            coupon_rate=0.0,
            frequency=frequency,
            issue=issue,
            maturity=maturity,
            day_count=day_count,
            business_day_convention=business_day_convention,
            redemption=redemption,
            bond_id=bond_id,
        )

    @property
    def is_zero_coupon(self) -> bool:
        """Return True if the bond pays no periodic coupons."""
        return self.coupon_rate == 0.0

    @property
    def redemption_amount(self) -> float:
        """Final principal payment amount at maturity."""
        return self.face * (self.redemption / 100.0)

    def schedule(self, calendar: Calendar = DEFAULT_CALENDAR) -> CouponSchedule:
        """Generate the coupon schedule for this bond."""
        return generate_schedule(
            issue=self.issue,
            maturity=self.maturity,
            frequency=self.frequency,
            business_day_convention=self.business_day_convention,
            calendar=calendar,
            eom_rule=self.eom_rule,
            stub_type=self.stub_type,
        )
