"""Approve/decline: hard policy rules first, then the risk model.

Rules catch things a model should never trade off (an unpaid late instalment,
going over the customer's limit). Everything else is a model decision with
reasons the customer can understand.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from app.installments import Cadence, evaluate, policy_for
from app.risk import RiskModel, Score
from app.schemas import CustomerProfile, Decision, Reason
from app.store import Store


@dataclass(frozen=True)
class CreditPolicy:
    min_order_minor: int = 5_000            # AED 50
    max_order_minor: int = 1_000_000        # AED 10,000
    customer_limit_minor: int = 1_500_000   # AED 15,000 outstanding across all plans


def to_minor(amount: Decimal) -> int:
    return int((amount * 100).to_integral_value())


def to_major(minor: int) -> Decimal:
    return (Decimal(minor) / 100).quantize(Decimal("0.01"))


def _reasons(items) -> list[Reason]:
    return [Reason(feature=c.feature, value=c.value, impact=c.impact, reason=c.reason) for c in items]


def _policy_decline(threshold: float, *reasons: str) -> Decision:
    return Decision(approved=False, decided_by="policy_rule", probability_of_default=None,
                    threshold=threshold, reasons=list(reasons), risk_factors=[], strengths=[])


def model_inputs(profile: CustomerProfile, amount_minor: int, cadence: Cadence) -> dict:
    # Four monthly payments span 3 months, four fortnightly payments about 2.
    duration = 3 if cadence == Cadence.MONTHLY else 2
    return {**profile.model_dump(), "amount": amount_minor / 100, "duration_months": duration}


def decide(*, customer_id: str, amount_minor: int, cadence: Cadence, profile: CustomerProfile,
           today: date, model: RiskModel, store: Store,
           policy: CreditPolicy = CreditPolicy()) -> Decision:
    t = model.threshold
    if amount_minor < policy.min_order_minor:
        return _policy_decline(t, f"Orders under AED {to_major(policy.min_order_minor):,} can't be split.")
    if amount_minor > policy.max_order_minor:
        return _policy_decline(t, f"Orders over AED {to_major(policy.max_order_minor):,} can't be split.")

    outstanding = 0
    for plan in store.plans_for_customer(customer_id):
        view = evaluate(plan.schedule, today, policy_for(plan.fee_mode), plan.created_on)
        if view.status == "in_arrears":
            return _policy_decline(t, "Your account is paused because of a late payment on another plan. Pay it to shop again.")
        outstanding += view.outstanding_minor
    if outstanding + amount_minor > policy.customer_limit_minor:
        headroom = max(policy.customer_limit_minor - outstanding, 0)
        d = _policy_decline(t, f"This order would take you over your AED {to_major(policy.customer_limit_minor):,} "
                               f"limit. You can split up to AED {to_major(headroom):,} right now.")
        d.approved_up_to = to_major(headroom) if headroom >= policy.min_order_minor else None
        return d

    applicant = model_inputs(profile, amount_minor, cadence)
    score: Score = model.score(applicant)
    decision = Decision(
        approved=score.approved, decided_by="model",
        probability_of_default=score.probability_of_default, threshold=t,
        reasons=[], risk_factors=_reasons(score.top_risk_factors), strengths=_reasons(score.top_strengths),
    )
    if score.approved:
        decision.reasons = [c.reason for c in score.reason_strengths[:2]]
    else:
        decision.reasons = [c.reason for c in score.reason_risk_factors]
        cap = model.max_approvable_amount(applicant, floor=policy.min_order_minor / 100)
        if cap is not None:
            decision.approved_up_to = Decimal(str(cap)).quantize(Decimal("0.01"))
            decision.reasons.append(f"You could split an order of up to AED {decision.approved_up_to:,}.")
    return decision
