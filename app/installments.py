"""Pay-in-4 schedules, missed-payment handling and (optional) late fees. Pure functions, no I/O.

Money is always an integer number of minor units (fils for AED, 1 AED = 100
fils), so splitting never loses or invents a fil to floating point.

Two ways to handle a missed payment:

* ``zero_fee`` (default): no fee and no interest, in line with Sharia-compliant
  BNPL. The customer gets reminders, their account is frozen for new purchases
  once the grace period ends, and a long-overdue plan is flagged for credit
  bureau reporting (AECB in the UAE, SIMAH in Saudi Arabia).
* ``late_fee``: the same steps plus a flat, capped late fee, kept to compare
  the two approaches.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum


class Cadence(str, Enum):
    MONTHLY = "monthly"
    BIWEEKLY = "biweekly"


class FeeMode(str, Enum):
    ZERO_FEE = "zero_fee"
    LATE_FEE = "late_fee"

    @classmethod
    def _missing_(cls, value):
        # "legacy_late_fee" is the name used in the docs for the comparison mode.
        return cls.LATE_FEE if value == "legacy_late_fee" else None


@dataclass(frozen=True)
class LateFeePolicy:
    grace_days: int = 3                # account freezes the day after the grace period ends
    bureau_report_days: int = 30       # days past due before a plan is flagged for the credit bureau
    reminder_days_before: int = 3      # friendly reminder this many days before each due date
    fee_minor: int = 2_500             # late_fee mode only: flat AED 25 per late instalment, never interest
    max_fee_share_of_instalment: float = 0.5   # fee can't exceed half the instalment
    plan_cap_share_of_order: float = 0.10      # all fees on a plan capped at 10% of the order


POLICIES = {
    FeeMode.ZERO_FEE: LateFeePolicy(fee_minor=0),
    FeeMode.LATE_FEE: LateFeePolicy(),
}


def policy_for(mode: FeeMode) -> LateFeePolicy:
    return POLICIES[FeeMode(mode)]


@dataclass
class Instalment:
    number: int
    amount_minor: int
    due_date: date
    paid_on: date | None = None

    def is_paid(self) -> bool:
        return self.paid_on is not None


@dataclass
class InstalmentView:
    number: int
    amount_minor: int
    due_date: date
    paid_on: date | None
    status: str          # paid | upcoming | due_today | overdue_in_grace | late
    days_past_due: int
    late_fee_minor: int


@dataclass
class CollectionsEvent:
    on: date
    instalment: int
    action: str  # reminder | due_reminder | overdue_reminder | account_frozen | bureau_flag | account_unfrozen


@dataclass
class PlanView:
    instalments: list[InstalmentView] = field(default_factory=list)
    events: list[CollectionsEvent] = field(default_factory=list)
    total_minor: int = 0
    paid_minor: int = 0
    outstanding_minor: int = 0
    late_fees_minor: int = 0
    days_past_due: int = 0              # oldest unpaid instalment, as of the view date
    status: str = "active"              # active | completed | in_arrears
    collections_stage: str = "current"  # current | reminder | frozen | bureau_reported


def split_amount(total_minor: int, parts: int = 4) -> list[int]:
    """Split evenly; any leftover fils go on the first instalment (paid at checkout)."""
    if total_minor <= 0:
        raise ValueError("Order total must be positive")
    if parts < 2:
        raise ValueError("Need at least two instalments")
    base, remainder = divmod(total_minor, parts)
    return [base + remainder] + [base] * (parts - 1)


def add_months(d: date, months: int) -> date:
    """Same day N months later, clamped to the month's last day (31 Jan -> 28/29 Feb)."""
    month_index = d.month - 1 + months
    year, month = d.year + month_index // 12, month_index % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def build_schedule(total_minor: int, start: date, cadence: Cadence = Cadence.MONTHLY,
                   parts: int = 4) -> list[Instalment]:
    amounts = split_amount(total_minor, parts)
    schedule = []
    for i, amount in enumerate(amounts):
        due = add_months(start, i) if cadence == Cadence.MONTHLY else start + timedelta(days=14 * i)
        schedule.append(Instalment(number=i + 1, amount_minor=amount, due_date=due))
    return schedule


def _raw_fee(inst: Instalment, as_of: date, policy: LateFeePolicy) -> tuple[int, int]:
    """(days_past_due, uncapped fee) for one instalment as of a date."""
    settled_or_today = inst.paid_on if inst.paid_on else as_of
    days_late = (settled_or_today - inst.due_date).days
    if days_late <= policy.grace_days:
        return max(days_late, 0), 0
    fee = min(policy.fee_minor, int(inst.amount_minor * policy.max_fee_share_of_instalment))
    return days_late, fee


def _events(inst: Instalment, created_on: date, as_of: date, policy: LateFeePolicy) -> list[CollectionsEvent]:
    """Reminders, freeze, bureau flag and unfreeze that have happened for one instalment by as_of."""
    planned = [
        (inst.due_date - timedelta(days=policy.reminder_days_before), "reminder"),
        (inst.due_date, "due_reminder"),
        (inst.due_date + timedelta(days=1), "overdue_reminder"),
        (inst.due_date + timedelta(days=policy.grace_days + 1), "account_frozen"),
        (inst.due_date + timedelta(days=policy.bureau_report_days), "bureau_flag"),
    ]
    out = []
    for on, action in planned:
        if on <= created_on or on > as_of:
            continue  # nothing on or before checkout (instalment 1 is paid there), nothing in the future
        if inst.paid_on and inst.paid_on <= on:
            continue  # already paid by then
        out.append(CollectionsEvent(on, inst.number, action))
    if inst.paid_on and inst.paid_on <= as_of and any(e.action == "account_frozen" for e in out):
        out.append(CollectionsEvent(inst.paid_on, inst.number, "account_unfrozen"))
    return out


def evaluate(schedule: list[Instalment], as_of: date,
             policy: LateFeePolicy = LateFeePolicy(), created_on: date | None = None) -> PlanView:
    """State of a plan on a given day: statuses, collections stage and any late fees (capped)."""
    created_on = created_on or min(i.due_date for i in schedule)
    total = sum(i.amount_minor for i in schedule)
    remaining_cap = int(total * policy.plan_cap_share_of_order)
    view = PlanView(total_minor=total)

    for inst in sorted(schedule, key=lambda i: i.number):
        days_late, fee = _raw_fee(inst, as_of, policy)
        fee = min(fee, remaining_cap)
        remaining_cap -= fee

        if inst.is_paid():
            status = "paid"
        elif as_of < inst.due_date:
            status = "upcoming"
        elif as_of == inst.due_date:
            status = "due_today"
        elif days_late <= policy.grace_days:
            status = "overdue_in_grace"
        else:
            status = "late"

        view.instalments.append(InstalmentView(
            number=inst.number, amount_minor=inst.amount_minor, due_date=inst.due_date,
            paid_on=inst.paid_on, status=status, days_past_due=max(days_late, 0), late_fee_minor=fee,
        ))
        view.events.extend(_events(inst, created_on, as_of, policy))
        view.late_fees_minor += fee
        if inst.is_paid():
            view.paid_minor += inst.amount_minor
        else:
            view.outstanding_minor += inst.amount_minor
            view.days_past_due = max(view.days_past_due, max(days_late, 0))

    # "Active again" only if no other instalment is still keeping the account paused that day.
    def still_frozen_by_other(e: CollectionsEvent) -> bool:
        return any(o.number != e.instalment
                   and o.due_date + timedelta(days=policy.grace_days + 1) <= e.on
                   and (o.paid_on is None or o.paid_on > e.on) for o in schedule)
    view.events = [e for e in view.events if e.action != "account_unfrozen" or not still_frozen_by_other(e)]
    view.events.sort(key=lambda e: (e.on, e.instalment))
    unpaid = [i for i in view.instalments if not i.paid_on]
    if not unpaid:
        view.status = "completed"
    elif view.days_past_due > policy.grace_days:
        view.status = "in_arrears"

    if view.days_past_due >= policy.bureau_report_days:
        view.collections_stage = "bureau_reported"
    elif view.days_past_due > policy.grace_days:
        view.collections_stage = "frozen"
    elif any(0 <= (i.due_date - as_of).days <= policy.reminder_days_before or i.status == "overdue_in_grace"
             for i in unpaid):
        view.collections_stage = "reminder"
    return view
