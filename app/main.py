from __future__ import annotations

import hashlib
import threading
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from app.decision import decide, to_major, to_minor
from app.installments import build_schedule, evaluate, policy_for
from app.model_card_page import render as render_model_card
from app.risk import get_model
from app.schemas import (CheckoutRequest, CheckoutResponse, CollectionsEventOut, Decision, InstalmentOut,
                         PaymentRequest, PlanOut, RiskRequest)
from app.store import Plan, Store

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = get_model()
    if not hasattr(app.state, "store"):
        app.state.store = Store()
    yield


app = FastAPI(
    title="Pay-in-4 checkout and credit risk API",
    version="1.0.0",
    description="Buy-now-pay-later checkout: real-time explainable credit decisions, "
                "instalment schedules and late-fee rules.",
    lifespan=lifespan,
)
_checkout_lock = threading.Lock()


EVENT_TEXT = {
    "reminder": "Reminder sent: instalment {n} is due in 3 days.",
    "due_reminder": "Reminder sent: instalment {n} is due today.",
    "overdue_reminder": "Reminder sent: instalment {n} is overdue.",
    "account_frozen": "Account paused for new purchases until instalment {n} is paid.",
    "bureau_flag": "Instalment {n} is 30 days overdue: flagged for credit bureau reporting (AECB / SIMAH).",
    "account_unfrozen": "Instalment {n} paid: account active again.",
}


def plan_out(plan: Plan, as_of: date) -> PlanOut:
    view = evaluate(plan.schedule, as_of, policy_for(plan.fee_mode), plan.created_on)
    return PlanOut(
        plan_id=plan.plan_id, customer_id=plan.customer_id, merchant=plan.merchant,
        currency=plan.currency, cadence=plan.cadence, fee_mode=plan.fee_mode, created_on=plan.created_on,
        as_of=as_of, down_payment=to_major(plan.down_payment_minor),
        order_total=to_major(view.total_minor + plan.down_payment_minor), days_past_due=view.days_past_due, collections_stage=view.collections_stage,
        can_shop=view.status != "in_arrears",
        status=view.status, total=to_major(view.total_minor), paid=to_major(view.paid_minor),
        outstanding=to_major(view.outstanding_minor), late_fees=to_major(view.late_fees_minor),
        instalments=[InstalmentOut(
            number=i.number, amount=to_major(i.amount_minor), due_date=i.due_date, paid_on=i.paid_on,
            status=i.status, days_past_due=i.days_past_due, late_fee=to_major(i.late_fee_minor),
        ) for i in view.instalments],
        collections_events=[CollectionsEventOut(on=e.on, instalment=e.instalment, action=e.action,
                                                description=EVENT_TEXT[e.action].format(n=e.instalment))
                            for e in view.events],
    )


@app.get("/", include_in_schema=False)
def checkout_page():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/model")
def model_card(request: Request):
    """Model card: data, excluded attributes, metrics, threshold and fairness check."""
    return request.app.state.model.card


@app.get("/model-card.json", include_in_schema=False)
def model_card_json(request: Request):
    return request.app.state.model.card


@app.get("/model-card", include_in_schema=False)
def model_card_page(request: Request):
    """The model card as a page. Send `Accept: application/json` to get the raw card instead."""
    accept = request.headers.get("accept", "")
    if "application/json" in accept and "text/html" not in accept:
        return JSONResponse(request.app.state.model.card)
    return HTMLResponse(render_model_card(request.app.state.model.card))


@app.post("/v1/risk/score", response_model=Decision)
def score(body: RiskRequest, request: Request):
    """Real-time approve/decline with reasons, without creating a plan."""
    return decide(customer_id=body.customer_id, amount_minor=to_minor(body.amount), cadence=body.cadence,
                  profile=body.profile, today=body.as_of or date.today(),
                  model=request.app.state.model, store=request.app.state.store)


@app.post("/v1/checkout", response_model=CheckoutResponse)
async def checkout(body: CheckoutRequest, request: Request,
                   idempotency_key: str | None = Header(None, max_length=128)):
    """Score the shopper and, if approved, create a pay-in-4 plan.

    Send an `Idempotency-Key` header so a retried request returns the same
    result instead of creating a second plan.
    """
    store: Store = request.app.state.store
    raw = await request.body()
    digest = hashlib.sha256(raw).hexdigest()

    with _checkout_lock:
        if idempotency_key:
            hit = store.get_idempotent(idempotency_key)
            if hit:
                if hit[0] != digest:
                    raise HTTPException(409, "Idempotency-Key was already used with a different request")
                return JSONResponse(hit[1], headers={"Idempotent-Replayed": "true"})

        today = body.start_date or date.today()
        order_minor = sum(to_minor(i.unit_price) * i.quantity for i in body.items)
        down_minor = to_minor(body.down_payment)
        if down_minor >= order_minor:
            raise HTTPException(422, "Down payment must be less than the order total")
        total_minor = order_minor - down_minor  # the financed amount: scored, split and scheduled
        decision = decide(customer_id=body.customer_id, amount_minor=total_minor, cadence=body.cadence,
                          profile=body.profile, today=today, model=request.app.state.model, store=store)
        plan = None
        if decision.approved:
            schedule = build_schedule(total_minor, today, body.cadence)
            schedule[0].paid_on = today  # first instalment is charged at checkout
            created = store.create_plan(body.customer_id, body.merchant, body.currency,
                                        body.cadence, today, schedule, body.fee_mode, down_minor)
            plan = plan_out(created, today)

        response = CheckoutResponse(status="approved" if decision.approved else "declined",
                                    order_total=to_major(order_minor), down_payment=to_major(down_minor),
                                    financed_total=to_major(total_minor), decision=decision, plan=plan)
        if idempotency_key:
            store.put_idempotent(idempotency_key, digest, response.model_dump(mode="json"))
        return response


@app.get("/v1/plans/{plan_id}", response_model=PlanOut)
def get_plan(plan_id: str, request: Request, as_of: date | None = None):
    """A plan's instalments, status and late fees. Pass `as_of` to see it on a future date."""
    plan = request.app.state.store.get_plan(plan_id)
    if not plan:
        raise HTTPException(404, "Plan not found")
    return plan_out(plan, as_of or date.today())


@app.get("/v1/customers/{customer_id}/plans", response_model=list[PlanOut])
def customer_plans(customer_id: str, request: Request, as_of: date | None = None):
    plans = request.app.state.store.plans_for_customer(customer_id)
    return [plan_out(p, as_of or date.today()) for p in plans]


@app.post("/v1/plans/{plan_id}/instalments/{number}/pay", response_model=PlanOut)
def pay(plan_id: str, number: int, request: Request, body: PaymentRequest | None = None):
    """Pay one instalment (plus any late fee on it). Instalments are paid in order."""
    store: Store = request.app.state.store
    with _checkout_lock:
        plan = store.get_plan(plan_id)
        if not plan:
            raise HTTPException(404, "Plan not found")
        paid_on = (body.paid_on if body else None) or date.today()
        target = next((i for i in plan.schedule if i.number == number), None)
        if target is None:
            raise HTTPException(404, "Instalment not found")
        if target.is_paid():
            raise HTTPException(409, "Instalment already paid")
        earliest_unpaid = min(i.number for i in plan.schedule if not i.is_paid())
        if number != earliest_unpaid:
            raise HTTPException(409, f"Pay instalment {earliest_unpaid} first")
        if paid_on < plan.created_on:
            raise HTTPException(422, "Payment date is before the plan started")
        target.paid_on = paid_on
        store.save_schedule(plan)
        return plan_out(plan, paid_on)
