import math

import numpy as np

from app.decision import model_inputs
from app.features import MODEL_FEATURES, PROTECTED
from app.installments import Cadence
from app.schemas import CustomerProfile
from tests.conftest import RISKY, STRONG


def applicant(profile, amount=1000):
    return model_inputs(CustomerProfile(**profile), amount * 100, Cadence.MONTHLY)


def test_protected_attributes_are_not_model_inputs(model):
    assert not set(PROTECTED) & set(MODEL_FEATURES)
    assert not set(PROTECTED) & set(model.column_owner)
    assert not set(PROTECTED) & set(CustomerProfile.model_fields)


def test_contributions_add_up_to_the_models_log_odds(model):
    a = applicant(RISKY)
    s = model.score(a)
    logit = math.log(s.probability_of_default / (1 - s.probability_of_default))
    avg = float(model.clf.intercept_[0] + model.clf.coef_[0] @ model.baseline)
    assert abs(sum(c.impact for c in s.contributions) - (logit - avg)) < 1e-2


def test_strong_profile_approved_risky_declined(model):
    assert model.score(applicant(STRONG)).approved
    risky = model.score(applicant(RISKY))
    assert not risky.approved
    assert risky.top_risk_factors and all(c.impact > 0 for c in risky.top_risk_factors)


def test_risk_rises_with_amount(model):
    ps = [model.score(applicant(STRONG, amt)).probability_of_default for amt in (100, 1000, 5000, 10000)]
    assert ps == sorted(ps)


def test_max_approvable_amount_is_on_the_boundary(model):
    # Find a borderline applicant: declined at AED 10,000, approved at AED 100.
    borderline = {**STRONG, "checking_account": "0_to_200", "savings": "under_100"}
    a = applicant(borderline, 10_000)
    assert not model.score(a).approved
    cap = model.max_approvable_amount(a)
    assert cap is not None and 100 <= cap < 10_000
    from app.risk import COUNTER_OFFER_MARGIN
    clear = lambda amount: model.score({**a, "amount": amount}).probability_of_default < model.threshold - COUNTER_OFFER_MARGIN  # noqa: E731
    assert model.score({**a, "amount": cap}).approved and clear(cap)
    assert not clear(cap + 20)  # the next step up would no longer be clearly below the cutoff


def test_model_card_has_metrics_and_fairness(model):
    card = model.card
    assert card["test_set"]["roc_auc"] > 0.7
    assert card["test_set"]["expected_cost_per_applicant"] < card["test_set"]["expected_cost_if_approve_all"]
    assert {"personal_status_sex", "age_group"} <= set(card["fairness_check"])
    assert 0 < card["decision_threshold"] < 1 and np.isfinite(card["decision_threshold"])


def test_reasons_are_plain_language_and_skip_product_terms(model):
    s = model.score(applicant(RISKY))
    shown = s.top_risk_factors + s.top_strengths
    assert all(c.feature != "duration_months" for c in shown)
    assert any("Current account balance: overdrawn. This raises your estimated risk." == c.reason for c in shown)


def test_paying_on_time_is_never_cited_as_a_reason_to_decline(model):
    borderline = {**STRONG, "checking_account": "0_to_200", "savings": "100_to_500", "housing": "rent",
                  "installment_rate": 3, "property": "real_estate"}
    s = model.score(applicant(borderline, 2377))
    assert not s.approved
    assert all(c.feature != "credit_history" for c in s.top_risk_factors)


def test_materiality_filter_drops_tiny_bullets_but_keeps_the_chart_data(model):
    from app.risk import Contribution, MATERIALITY_THRESHOLD, material
    items = [Contribution("housing", "rent", 0.31), Contribution("job", "skilled", 0.04)]
    assert [c.feature for c in material(items)] == ["housing"]
    # Nothing is above the threshold: still keep the single strongest one.
    tiny = [Contribution("job", "skilled", 0.04), Contribution("dependents", 1, 0.01)]
    assert [c.feature for c in material(tiny)] == ["job"]
    assert material([]) == []

    s = model.score(applicant(RISKY))
    assert all(abs(c.impact) >= MATERIALITY_THRESHOLD for c in s.reason_risk_factors[1:])
    assert len(s.reason_risk_factors) >= 1
    # The bar chart still gets every top factor, small or not.
    assert len(s.top_risk_factors) >= len(s.reason_risk_factors)


def test_approved_reasons_have_no_redundant_approved_bullet(model):
    from app.decision import decide
    from app.installments import Cadence
    from app.schemas import CustomerProfile
    from app.store import Store
    from datetime import date
    d = decide(customer_id="c", amount_minor=100_000, cadence=Cadence.MONTHLY, profile=CustomerProfile(**STRONG),
               today=date(2026, 1, 1), model=model, store=Store(":memory:"))
    assert d.approved and "Approved." not in d.reasons and d.reasons
