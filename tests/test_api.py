from tests.conftest import RISKY, STRONG

BORDERLINE = {**STRONG, "checking_account": "0_to_200", "savings": "under_100"}


def checkout(client, profile=STRONG, price="1999.99", customer="cust_1", key=None, start="2026-01-31", **extra):
    headers = {"Idempotency-Key": key} if key else {}
    body = {"customer_id": customer, "merchant": "Demo Electronics", "profile": profile,
            "items": [{"name": "Phone", "unit_price": price, "quantity": 1}], "start_date": start, **extra}
    return client.post("/v1/checkout", json=body, headers=headers)


def test_health_and_page(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert "Pay in 4" in client.get("/").text


def test_approved_checkout_creates_plan_with_first_payment_taken(client):
    r = checkout(client)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "approved" and body["decision"]["decided_by"] == "model"
    plan = body["plan"]
    assert [i["amount"] for i in plan["instalments"]] == ["500.02", "499.99", "499.99", "499.99"]
    assert [i["due_date"] for i in plan["instalments"]] == ["2026-01-31", "2026-02-28", "2026-03-31", "2026-04-30"]
    assert plan["instalments"][0]["status"] == "paid"
    assert plan["paid"] == "500.02" and plan["outstanding"] == "1499.97"


def test_declined_checkout_explains_why_and_creates_no_plan(client):
    body = checkout(client, profile=RISKY, customer="cust_risky").json()
    assert body["status"] == "declined" and body["plan"] is None
    assert body["decision"]["reasons"] and body["decision"]["risk_factors"]
    assert client.get("/v1/customers/cust_risky/plans").json() == []


def test_borderline_customer_gets_a_counter_offer(client):
    body = checkout(client, profile=BORDERLINE, price="9500.00").json()
    assert body["status"] == "declined"
    up_to = float(body["decision"]["approved_up_to"])
    assert 50 <= up_to < 9500
    retry = checkout(client, profile=BORDERLINE, price=f"{up_to:.2f}").json()
    assert retry["status"] == "approved"


def test_idempotent_retry_returns_same_plan(client):
    first = checkout(client, key="order-123")
    again = checkout(client, key="order-123")
    assert again.headers.get("Idempotent-Replayed") == "true"
    assert first.json()["plan"]["plan_id"] == again.json()["plan"]["plan_id"]
    assert len(client.get("/v1/customers/cust_1/plans").json()) == 1


def test_idempotency_key_reuse_with_different_body_is_rejected(client):
    checkout(client, key="order-9")
    assert checkout(client, key="order-9", price="10.00").status_code == 409


def test_order_limits_are_policy_declines(client):
    small = checkout(client, price="20.00").json()
    assert small["status"] == "declined" and small["decision"]["decided_by"] == "policy_rule"
    big = checkout(client, price="20000.00").json()
    assert big["status"] == "declined" and big["decision"]["decided_by"] == "policy_rule"


def test_customer_limit_across_plans(client):
    for _ in range(2):
        assert checkout(client, price="7000.00", customer="cust_limit").json()["status"] == "approved"
    third = checkout(client, price="7000.00", customer="cust_limit").json()
    assert third["status"] == "declined" and third["decision"]["decided_by"] == "policy_rule"
    assert third["decision"]["approved_up_to"] == "4500.00"  # 15,000 limit - 2 x 5,250 outstanding


def test_zero_fee_mode_is_default_and_freezes_instead_of_charging(client):
    plan = checkout(client, customer="cust_late").json()["plan"]
    pid = plan["plan_id"]
    assert plan["fee_mode"] == "zero_fee" and plan["collections_stage"] == "current"

    in_grace = client.get(f"/v1/plans/{pid}", params={"as_of": "2026-03-02"}).json()  # day 2 past due
    assert in_grace["collections_stage"] == "reminder" and in_grace["can_shop"]

    frozen = client.get(f"/v1/plans/{pid}", params={"as_of": "2026-03-05"}).json()   # day 5
    assert frozen["collections_stage"] == "frozen" and not frozen["can_shop"]
    assert frozen["late_fees"] == "0.00" and frozen["instalments"][1]["late_fee"] == "0.00"
    actions = [e["action"] for e in frozen["collections_events"]]
    assert actions == ["reminder", "due_reminder", "overdue_reminder", "account_frozen"]

    blocked = checkout(client, customer="cust_late", start="2026-03-05").json()
    assert blocked["status"] == "declined" and "paused" in blocked["decision"]["reasons"][0]

    reported = client.get(f"/v1/plans/{pid}", params={"as_of": "2026-03-30"}).json()  # day 30
    assert reported["collections_stage"] == "bureau_reported"
    assert "bureau_flag" in [e["action"] for e in reported["collections_events"]]

    paid = client.post(f"/v1/plans/{pid}/instalments/2/pay", json={"paid_on": "2026-03-05"}).json()
    assert paid["status"] == "active" and paid["can_shop"] and paid["late_fees"] == "0.00"
    assert paid["collections_events"][-1]["action"] == "account_unfrozen"
    assert checkout(client, customer="cust_late", start="2026-03-05").json()["status"] == "approved"


def test_late_fee_mode_for_comparison(client):
    plan = checkout(client, customer="cust_fee", fee_mode="late_fee").json()["plan"]
    later = client.get(f"/v1/plans/{plan['plan_id']}", params={"as_of": "2026-03-05"}).json()
    assert later["fee_mode"] == "late_fee" and later["late_fees"] == "25.00"
    assert later["instalments"][1]["status"] == "late" and later["instalments"][1]["days_past_due"] == 5
    assert later["collections_stage"] == "frozen"


def test_instalments_must_be_paid_in_order_and_once(client):
    pid = checkout(client).json()["plan"]["plan_id"]
    assert client.post(f"/v1/plans/{pid}/instalments/3/pay", json={"paid_on": "2026-02-01"}).status_code == 409
    assert client.post(f"/v1/plans/{pid}/instalments/1/pay", json={"paid_on": "2026-02-01"}).status_code == 409
    for n, day in [(2, "2026-02-27"), (3, "2026-03-30"), (4, "2026-04-29")]:
        r = client.post(f"/v1/plans/{pid}/instalments/{n}/pay", json={"paid_on": day})
        assert r.status_code == 200
    assert r.json()["status"] == "completed" and r.json()["late_fees"] == "0.00"


def test_not_found_and_validation(client):
    assert client.get("/v1/plans/plan_missing").status_code == 404
    bad = {"customer_id": "c", "amount": "100", "profile": {"age": 30}}
    assert client.post("/v1/risk/score", json=bad).status_code == 422  # no protected fields accepted


def test_risk_score_endpoint_and_model_card(client):
    r = client.post("/v1/risk/score", json={"customer_id": "c", "amount": "800", "profile": STRONG,
                                            "as_of": "2026-01-01"}).json()
    assert r["approved"] and 0 <= r["probability_of_default"] < r["threshold"]
    assert client.get("/v1/model").json()["model"] == "logistic_regression"


def test_zero_fee_is_the_default_and_legacy_alias_selects_late_fee(client):
    assert checkout(client, customer="c_default").json()["plan"]["fee_mode"] == "zero_fee"
    legacy = checkout(client, customer="c_legacy", fee_mode="legacy_late_fee").json()["plan"]
    assert legacy["fee_mode"] == "late_fee"
    assert checkout(client, customer="c_bad", fee_mode="nonsense").status_code == 422


def test_counter_offer_as_upfront_difference(client):
    declined = checkout(client, profile=BORDERLINE, price="9500.00").json()
    up_to = declined["decision"]["approved_up_to"]
    down = f"{9500 - float(up_to):.2f}"
    body = checkout(client, profile=BORDERLINE, price="9500.00", down_payment=down).json()
    assert body["status"] == "approved"
    assert body["order_total"] == "9500.00" and body["down_payment"] == down
    assert body["financed_total"] == up_to and body["plan"]["total"] == up_to


def test_down_payment_must_be_less_than_the_order(client):
    assert checkout(client, price="500.00", down_payment="500.00").status_code == 422
    assert checkout(client, price="500.00", down_payment="-1").status_code == 422


def test_legacy_late_fee_mode_via_api_charges_25_after_grace(client):
    plan = checkout(client, customer="cust_legacy2", fee_mode="legacy_late_fee").json()["plan"]
    pid = plan["plan_id"]  # instalment 2 due 2026-02-28
    assert client.get(f"/v1/plans/{pid}", params={"as_of": "2026-03-03"}).json()["late_fees"] == "0.00"  # day 3
    late = client.get(f"/v1/plans/{pid}", params={"as_of": "2026-03-04"}).json()                          # day 4
    assert late["fee_mode"] == "late_fee" and late["late_fees"] == "25.00" and not late["can_shop"]


def test_model_card_page_and_json(client):
    page = client.get("/model-card")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    html = page.text
    for needle in ("Overview &amp; model selection", "Holdout test performance", "Fairness audit",
                   "Dataset quirks &amp; production caveats", "Limitations", "View raw JSON",
                   "No checking account (A14)", "AECB", "Gradient boosting", "Confusion matrix"):
        assert needle in html, needle
    raw = client.get("/model-card.json").json()
    assert raw == client.get("/v1/model").json() == client.get("/model-card", headers={"Accept": "application/json"}).json()
    assert f"{raw['test_set']['roc_auc']:.3f}" in html


def _fils(amount: str) -> int:
    from decimal import Decimal
    return int(Decimal(amount) * 100)


def test_partial_split_reconciles_to_the_exact_cart_in_fils(client):
    declined = checkout(client, profile=BORDERLINE, price="9500.00", customer="cust_part").json()
    up_to = declined["decision"]["approved_up_to"]
    down = f"{9500 - float(up_to):.2f}"
    body = checkout(client, profile=BORDERLINE, price="9500.00", customer="cust_part", down_payment=down).json()
    assert body["status"] == "approved"
    plan = body["plan"]
    instalments = sum(_fils(i["amount"]) for i in plan["instalments"])
    assert _fils(plan["down_payment"]) + instalments == _fils(body["order_total"]) == 950_000
    assert plan["order_total"] == body["order_total"] and plan["total"] == body["financed_total"]
    # Paid at checkout = the upfront payment + the first instalment; the rest is outstanding.
    paid_today = _fils(plan["down_payment"]) + _fils(plan["paid"])
    assert paid_today + _fils(plan["outstanding"]) == 950_000
    # The risk shown next to "approve below 14%" is strictly below the cutoff, even at one decimal.
    risk = body["decision"]["probability_of_default"]
    assert risk < body["decision"]["threshold"] - 0.001
    assert f"{int(risk * 1000) / 10:.1f}" != "14.0"
    # Persisted: reading the plan back keeps the upfront payment.
    again = client.get(f"/v1/plans/{plan['plan_id']}").json()
    assert again["down_payment"] == plan["down_payment"] and again["order_total"] == "9500.00"


def test_counter_offer_limit_stays_clearly_below_the_cutoff(model):
    from app.decision import model_inputs
    from app.installments import Cadence
    from app.schemas import CustomerProfile
    a = model_inputs(CustomerProfile(**BORDERLINE), 950_000, Cadence.MONTHLY)
    cap = model.max_approvable_amount(a)
    assert cap is not None
    p = model.score({**a, "amount": cap}).probability_of_default
    assert p < model.threshold - 0.001


def test_zero_fee_delinquency_end_to_end(client):
    plan = checkout(client, customer="cust_e2e").json()["plan"]
    pid = plan["plan_id"]                                   # instalment 2 is due 2026-02-28
    day2 = client.get(f"/v1/plans/{pid}", params={"as_of": "2026-03-02"}).json()
    assert day2["late_fees"] == "0.00" and day2["can_shop"] and day2["status"] == "active"
    day5 = client.get(f"/v1/plans/{pid}", params={"as_of": "2026-03-05"}).json()
    assert day5["late_fees"] == "0.00" and not day5["can_shop"] and day5["status"] == "in_arrears"
    blocked = checkout(client, customer="cust_e2e", start="2026-03-05").json()
    assert blocked["status"] == "declined" and blocked["decision"]["decided_by"] == "policy_rule"
    day32 = client.get(f"/v1/plans/{pid}", params={"as_of": "2026-04-01"}).json()
    assert day32["late_fees"] == "0.00" and day32["collections_stage"] == "bureau_reported"
    assert all(i["late_fee"] == "0.00" for i in day32["instalments"])
    assert "bureau_flag" in [e["action"] for e in day32["collections_events"]]


def test_legacy_mode_caps_through_the_api(client):
    plan = checkout(client, customer="cust_cap", price="80.00", fee_mode="late_fee").json()["plan"]
    late = client.get(f"/v1/plans/{plan['plan_id']}", params={"as_of": "2026-03-05"}).json()
    # AED 20 instalments: half the instalment would be AED 10, but 10% of the AED 80 order is AED 8.
    assert late["late_fees"] == "8.00"
    big = checkout(client, customer="cust_25", fee_mode="late_fee").json()["plan"]
    assert client.get(f"/v1/plans/{big['plan_id']}", params={"as_of": "2026-03-04"}).json()["late_fees"] == "25.00"
