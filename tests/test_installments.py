from datetime import date, timedelta

import pytest

from app.installments import (Cadence, LateFeePolicy, add_months, build_schedule, evaluate,
                              split_amount)


def test_split_puts_leftover_fils_on_first_instalment():
    assert split_amount(199_999) == [50_002, 49_999, 49_999, 49_999]
    assert sum(split_amount(199_999)) == 199_999


@pytest.mark.parametrize("total", [1, 3, 4, 101, 999_999, 1_000_000])
def test_split_never_loses_money(total):
    parts = split_amount(total) if total >= 4 else None
    if parts:
        assert sum(parts) == total and max(parts) - min(parts) <= 3


def test_split_rejects_non_positive():
    with pytest.raises(ValueError):
        split_amount(0)


def test_add_months_clamps_to_month_end():
    assert add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)
    assert add_months(date(2028, 1, 31), 1) == date(2028, 2, 29)  # leap year
    assert add_months(date(2026, 11, 30), 3) == date(2027, 2, 28)


def test_monthly_and_biweekly_schedules():
    monthly = build_schedule(40_000, date(2026, 1, 15))
    assert [i.due_date for i in monthly] == [date(2026, 1, 15), date(2026, 2, 15),
                                             date(2026, 3, 15), date(2026, 4, 15)]
    biweekly = build_schedule(40_000, date(2026, 1, 15), Cadence.BIWEEKLY)
    assert [i.due_date for i in biweekly] == [date(2026, 1, 15), date(2026, 1, 29),
                                              date(2026, 2, 12), date(2026, 2, 26)]


def test_no_fee_inside_grace_period_then_flat_fee():
    s = build_schedule(400_000, date(2026, 1, 1))
    s[0].paid_on = date(2026, 1, 1)
    due = s[1].due_date
    in_grace = evaluate(s, date(2026, 2, 4))  # 3 days late
    assert in_grace.instalments[1].status == "overdue_in_grace"
    assert in_grace.late_fees_minor == 0 and in_grace.status == "active"
    late = evaluate(s, date(2026, 2, 5))      # 4 days late
    assert (late.instalments[1].due_date, late.instalments[1].status) == (due, "late")
    assert late.late_fees_minor == 2_500 and late.status == "in_arrears"


def test_fee_never_more_than_half_the_instalment():
    s = build_schedule(8_000, date(2026, 1, 1))  # AED 20 instalments
    s[0].paid_on = date(2026, 1, 1)
    view = evaluate(s, date(2026, 3, 1), LateFeePolicy(plan_cap_share_of_order=1.0))
    assert view.instalments[1].late_fee_minor == 1_000  # 50% of AED 20, not AED 25


def test_total_fees_capped_at_share_of_order():
    s = build_schedule(40_000, date(2026, 1, 1))  # AED 400 order -> cap AED 40
    view = evaluate(s, date(2026, 12, 31))       # everything badly late
    assert view.late_fees_minor == 4_000


def test_paying_late_keeps_the_fee_but_clears_arrears():
    s = build_schedule(400_000, date(2026, 1, 1))
    s[0].paid_on = date(2026, 1, 1)
    s[1].paid_on = date(2026, 2, 10)
    view = evaluate(s, date(2026, 2, 10))
    assert view.instalments[1].late_fee_minor == 2_500
    assert view.status == "active"


def test_completed_plan():
    s = build_schedule(400_000, date(2026, 1, 1))
    for i in s:
        i.paid_on = i.due_date
    view = evaluate(s, date(2026, 5, 1))
    assert view.status == "completed" and view.outstanding_minor == 0 and view.late_fees_minor == 0


def test_custom_policy():
    s = build_schedule(400_000, date(2026, 1, 1))
    s[0].paid_on = date(2026, 1, 1)
    view = evaluate(s, date(2026, 2, 2), LateFeePolicy(grace_days=0, fee_minor=1_000))
    assert view.late_fees_minor == 1_000


def test_zero_fee_policy_never_charges():
    from app.installments import FeeMode, policy_for
    s = build_schedule(400_000, date(2026, 1, 1))
    s[0].paid_on = date(2026, 1, 1)
    view = evaluate(s, date(2026, 12, 31), policy_for(FeeMode.ZERO_FEE))
    assert view.late_fees_minor == 0 and view.status == "in_arrears"
    assert view.collections_stage == "bureau_reported"


def test_collections_stage_timeline():
    from app.installments import FeeMode, policy_for
    p = policy_for(FeeMode.ZERO_FEE)
    s = build_schedule(400_000, date(2026, 1, 1))
    s[0].paid_on = date(2026, 1, 1)
    stage = lambda d: evaluate(s, d, p).collections_stage  # noqa: E731
    assert stage(date(2026, 1, 20)) == "current"
    assert stage(date(2026, 1, 29)) == "reminder"         # 3 days before 1 Feb
    assert stage(date(2026, 2, 4)) == "reminder"          # day 3, still in grace
    assert stage(date(2026, 2, 5)) == "frozen"            # day 4
    assert stage(date(2026, 3, 2)) == "frozen"            # day 29
    assert stage(date(2026, 3, 3)) == "bureau_reported"   # day 30


def test_no_events_on_or_before_checkout():
    s = build_schedule(400_000, date(2026, 1, 1))
    s[0].paid_on = date(2026, 1, 1)
    assert all(e.on > date(2026, 1, 1) for e in evaluate(s, date(2026, 6, 1)).events)


def test_unfreeze_only_when_nothing_else_is_overdue():
    s = build_schedule(400_000, date(2026, 1, 1))
    s[0].paid_on = date(2026, 1, 1)
    s[1].paid_on = date(2026, 3, 10)  # #2 paid late, but #3 (due 1 Mar) is also past grace by then
    actions = [e.action for e in evaluate(s, date(2026, 3, 10)).events]
    assert "account_unfrozen" not in actions
    s[2].paid_on = date(2026, 3, 11)
    events = evaluate(s, date(2026, 3, 11)).events
    assert [(e.instalment, e.action) for e in events if e.action == "account_unfrozen"] == [(3, "account_unfrozen")]


def test_zero_fee_day_by_day_always_zero_fils():
    from app.installments import FeeMode, policy_for
    p = policy_for(FeeMode.ZERO_FEE)
    s = build_schedule(400_000, date(2026, 1, 1))
    s[0].paid_on = date(2026, 1, 1)
    due = s[1].due_date  # 1 Feb
    for days, stage, status in [(1, "reminder", "active"), (3, "reminder", "active"),
                                (4, "frozen", "in_arrears"), (29, "frozen", "in_arrears"),
                                (30, "bureau_reported", "in_arrears"), (90, "bureau_reported", "in_arrears")]:
        view = evaluate(s, due + timedelta(days=days), p)
        assert view.collections_stage == stage and view.status == status, days
        assert view.late_fees_minor == 0 and all(i.late_fee_minor == 0 for i in view.instalments), days


def test_legacy_late_fee_mode_keeps_flat_fee_and_both_caps():
    from app.installments import FeeMode, policy_for
    p = policy_for(FeeMode.LATE_FEE)
    # AED 4,000 order: AED 1,000 instalments, so the flat AED 25 applies after the grace period.
    s = build_schedule(400_000, date(2026, 1, 1))
    s[0].paid_on = date(2026, 1, 1)
    assert evaluate(s, s[1].due_date + timedelta(days=3), p).late_fees_minor == 0
    assert evaluate(s, s[1].due_date + timedelta(days=4), p).late_fees_minor == 2_500
    # AED 20 instalments (AED 80 order): the fee is far below AED 25. With the order cap relaxed it is half
    # the instalment (AED 10); with the default policy the 10% order cap (AED 8) binds first.
    small = build_schedule(8_000, date(2026, 1, 1))
    small[0].paid_on = date(2026, 1, 1)
    relaxed = LateFeePolicy(plan_cap_share_of_order=1.0)
    assert evaluate(small, date(2026, 2, 10), relaxed).instalments[1].late_fee_minor == 1_000
    assert evaluate(small, date(2026, 2, 10), p).instalments[1].late_fee_minor == 800
    # AED 400 order: AED 25 + AED 15 = the 10% cap of AED 40, however late.
    capped = build_schedule(40_000, date(2026, 1, 1))
    capped[0].paid_on = date(2026, 1, 1)
    view = evaluate(capped, date(2026, 12, 31), p)
    assert view.late_fees_minor == 4_000 and [i.late_fee_minor for i in view.instalments] == [0, 2_500, 1_500, 0]


def test_store_creates_its_folder_and_migrates_old_databases(tmp_path):
    import sqlite3
    from app.store import Store
    nested = tmp_path / "data" / "deeper" / "pay.db"
    s = Store(str(nested))
    assert nested.exists()
    plan = s.create_plan("c", "m", "AED", Cadence.MONTHLY, date(2026, 1, 1),
                         build_schedule(10_000, date(2026, 1, 1)), down_payment_minor=1_234)
    assert s.get_plan(plan.plan_id).down_payment_minor == 1_234

    old = tmp_path / "old.db"   # a database from before down payments existed
    conn = sqlite3.connect(old)
    conn.executescript("CREATE TABLE plans (plan_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, merchant TEXT NOT NULL,"
                       " currency TEXT NOT NULL, cadence TEXT NOT NULL, created_on TEXT NOT NULL, schedule TEXT NOT NULL,"
                       " fee_mode TEXT NOT NULL DEFAULT 'zero_fee');"
                       "INSERT INTO plans VALUES ('p1','c','m','AED','monthly','2026-01-01','[]','zero_fee');")
    conn.commit(); conn.close()
    assert Store(str(old)).get_plan("p1").down_payment_minor == 0
