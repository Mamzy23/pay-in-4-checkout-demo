from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.features import CODES
from app.installments import Cadence, FeeMode


def _choices(feature: str):
    return Literal[tuple(dict.fromkeys(CODES[feature].values()))]  # type: ignore[misc]


class CustomerProfile(BaseModel):
    """What the risk model knows about the shopper. No sex, age or nationality."""
    model_config = ConfigDict(extra="forbid")

    checking_account: _choices("checking_account") = "0_to_200"
    credit_history: _choices("credit_history") = "existing_paid_on_time"
    purpose: _choices("purpose") = "electronics"
    savings: _choices("savings") = "under_100"
    employment: _choices("employment") = "1_to_4y"
    property: _choices("property") = "car_or_other"
    other_installment_plans: _choices("other_installment_plans") = "none"
    housing: _choices("housing") = "own"
    job: _choices("job") = "skilled"
    installment_rate: int = Field(2, ge=1, le=4, description="1 = small share of income, 4 = large")
    residence_years: int = Field(2, ge=1, le=4)
    existing_credits: int = Field(1, ge=1, le=4)
    dependents: int = Field(1, ge=1, le=2)


class CartItem(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    unit_price: Decimal = Field(gt=0, max_digits=10, decimal_places=2, description="In AED")
    quantity: int = Field(1, ge=1, le=99)


class RiskRequest(BaseModel):
    customer_id: str = Field(min_length=1, max_length=64)
    amount: Decimal = Field(gt=0, max_digits=10, decimal_places=2, description="Order total in AED")
    cadence: Cadence = Cadence.MONTHLY
    profile: CustomerProfile = CustomerProfile()
    as_of: date | None = Field(None, description="Override today's date, for demos and tests")


class CheckoutRequest(BaseModel):
    customer_id: str = Field(min_length=1, max_length=64)
    merchant: str = Field(min_length=1, max_length=80)
    currency: Literal["AED"] = "AED"
    items: list[CartItem] = Field(min_length=1, max_length=50)
    cadence: Cadence = Cadence.MONTHLY
    fee_mode: FeeMode = Field(
        FeeMode.ZERO_FEE,
        description="zero_fee (Sharia-compliant, default) or late_fee (legacy comparison mode; "
                    "legacy_late_fee is accepted as an alias)")
    down_payment: Decimal = Field(
        Decimal("0.00"), ge=0, max_digits=10, decimal_places=2,
        description="AED paid upfront on top of the instalments. Only the rest of the order (the financed "
                    "amount) is scored and split in 4. Used for the 'pay the difference now' counter-offer.")
    profile: CustomerProfile = CustomerProfile()
    start_date: date | None = Field(None, description="Override today's date, for demos and tests")


class Reason(BaseModel):
    feature: str
    value: str | int | float
    impact: float = Field(description="Log-odds points; positive pushes towards decline")
    reason: str


class Decision(BaseModel):
    approved: bool
    decided_by: Literal["policy_rule", "model"]
    probability_of_default: float | None
    threshold: float
    reasons: list[str]
    risk_factors: list[Reason]
    strengths: list[Reason]
    approved_up_to: Decimal | None = Field(
        None, description="If declined, the largest order (AED) this customer would be approved for"
    )


class InstalmentOut(BaseModel):
    number: int
    amount: Decimal
    due_date: date
    paid_on: date | None
    status: str
    days_past_due: int
    late_fee: Decimal


class CollectionsEventOut(BaseModel):
    on: date
    instalment: int
    action: str
    description: str


class PlanOut(BaseModel):
    plan_id: str
    customer_id: str
    merchant: str
    currency: str
    cadence: Cadence
    fee_mode: FeeMode
    created_on: date
    as_of: date
    status: str
    total: Decimal
    paid: Decimal
    outstanding: Decimal
    late_fees: Decimal
    days_past_due: int
    down_payment: Decimal = Field(Decimal("0.00"), description="Paid upfront at checkout, outside the 4 instalments")
    order_total: Decimal = Field(description="down_payment + total: always the exact cart total")
    collections_stage: str = Field(description="current | reminder | frozen | bureau_reported")
    can_shop: bool = Field(description="False while the account is frozen by a late payment")
    instalments: list[InstalmentOut]
    collections_events: list[CollectionsEventOut]


class CheckoutResponse(BaseModel):
    status: Literal["approved", "declined"]
    order_total: Decimal
    down_payment: Decimal = Field(Decimal("0.00"), description="Paid upfront, outside the plan")
    financed_total: Decimal = Field(Decimal("0.00"), description="order_total minus down_payment: what is scored and split")
    decision: Decision
    plan: PlanOut | None = None


class PaymentRequest(BaseModel):
    paid_on: date | None = Field(None, description="Override today's date, for demos and tests")
