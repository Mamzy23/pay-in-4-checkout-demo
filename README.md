# Pay in 4: BNPL checkout with a real-time, explainable credit decision

A small buy-now-pay-later service: a shopper splits an order into four interest-free payments, and a credit risk API decides in milliseconds whether to approve, says why in plain language, and offers a smaller amount when it can't approve the full one.

**[Live demo](https://pay-in-4-checkout.onrender.com)** · **[90-Second Demo Video]** · [Model card](https://pay-in-4-checkout.onrender.com/model-card) · [API docs](https://pay-in-4-checkout.onrender.com/docs)

> The demo runs on Render's free tier, so the first request after it has been idle can take about 50 seconds while the service wakes up. Data resets whenever it restarts.

**Stack:** Python 3.13, FastAPI, scikit-learn, SQLite, vanilla JS, Docker, GitHub Actions.

### Why this mirrors real GCC BNPL engineering

- **Zero-late-fee, Sharia-compliant delinquency flow.** No fees and no interest by default. Missed payments lead to reminders, a pause on new purchases after a 3-day grace period, and an AECB / SIMAH bureau flag at 30 days. A flat, capped late fee exists only as a comparison mode.
- **Money is integer fils.** Totals, splits and upfront payments are whole fils, so an order always reconciles to the exact cart total (AED 2,377.50 is 594.39 today, then 3 × 594.37).
- **Idempotent checkout.** An `Idempotency-Key` header makes retries safe: the same plan comes back instead of a second charge.
- **Policy before ML.** Hard rules (order limits, an account paused for a late payment, the customer's credit limit) decline before the model runs, so a model can never trade them off.
- **Cost-sensitive, explainable scoring.** A logistic regression with exact per-factor explanations, a threshold chosen from a 5:1 cost matrix, a fairness audit on attributes the model never sees, and a published [model card](/model-card).

### Quick start

```bash
# Docker (also what Render / Railway / Fly.io run; they set $PORT)
docker build -t pay-in-4 . && docker run -p 8000:8000 pay-in-4

# Local
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m ml.train && uvicorn app.main:app --port 8000
pytest -q
```

Then open http://localhost:8000.

![Checkout flow](docs/flow.svg)

## What it does

| | |
|---|---|
| **Real-time credit decision** | `POST /v1/checkout` scores the shopper with a logistic regression model and returns approve/decline, the probability of default, and the top factors for and against. |
| **Exact explanations** | Each reason is the feature's real contribution to the model's log-odds versus an average applicant. The contributions add up to the score, so the explanation *is* the model (tested). |
| **Counter-offer** | When the model declines, a binary search finds the largest order it would approve: "You could split an order of up to AED 810." The checkout page offers it as "Pay AED 1,770.00 today, then 3 × AED 202.50": the order total stays the same, the shopper pays the difference upfront (`down_payment` on `POST /v1/checkout`), and only the approved amount is scored and split. The plan reports `down_payment` and `order_total`, so upfront + instalments always equals the cart to the fil. The offer is kept at least 0.1 points under the cutoff so it never reads "14.0% (approve below 14%)". |
| **Policy rules before the model** | Orders outside AED 50 to 10,000, a late payment on another plan, or going over a AED 15,000 customer limit are declined by rule, never traded off by the model. |
| **Pay-in-4 schedules** | Monthly or fortnightly. First payment at checkout. Split in whole fils, with leftover fils on the first payment: AED 2,377.50 is 594.39 today and then 3 × 594.37, and the checkout page shows exactly that. 31 Jan + 1 month is 28 Feb. |
| **No late fees by default** | Sharia-compliant handling of missed payments: reminders 3 days before and on the due date, new purchases paused after a 3-day grace period, and a flag for credit bureau reporting (AECB in the UAE, SIMAH in Saudi Arabia) at 30 days overdue. Paying clears the pause. |
| **Late-fee mode, to compare** | `fee_mode: "late_fee"` (`"legacy_late_fee"` is accepted as an alias; responses say `late_fee`) adds a flat AED 25 after the grace period, never more than half the instalment and capped at 10% of the order, so the two approaches can be compared side by side. |
| **Idempotent checkout** | Send an `Idempotency-Key` header and a retried request returns the same plan instead of charging twice. Reusing a key with a different body returns 409. |
| **Fairness by design** | Sex, marital status, age, nationality and telephone are not model inputs, and the API rejects them. The training script still reports approval rates by those groups on the test set. |
| **Checkout page** | `/` is a demo store: pick a shopper profile, check out, read the decision, then move the date forward to watch reminders, the account pause and the bureau flag appear, and pay instalments. |

## The model

Data: [UCI Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), 1,000 applicants, 30% defaulted (CC BY 4.0).

Run `python -m ml.train` to retrain. It writes [`models/model_card.json`](models/model_card.json), which `GET /v1/model` serves.

**Choosing the model.** Gradient boosting scored slightly higher in 5-fold cross-validation (ROC AUC 0.786 vs 0.768). I shipped logistic regression anyway: a credit decision has to be explainable to the customer, and a linear model's explanation is exact rather than approximated.

**Choosing the threshold.** The dataset comes with a cost matrix: approving someone who defaults costs 5 times more than turning away someone who would have paid. The threshold (approve below 14% estimated default risk) is the one that minimises that cost on out-of-fold training predictions. The test set was only used once, at the end.

**Held-out test set (200 applicants):**

| Metric | Value |
|---|---|
| ROC AUC | 0.794 |
| Brier score | 0.160 |
| Approval rate | 26.5% |
| Default rate among approved | 11.3% (vs 30% overall) |
| Expected cost per applicant | 0.62 (vs 1.50 if everyone is approved) |

**Fairness check (test set).** Approval rates for women and men are almost equal (26.2% vs 26.6%). Under-25s are approved about half as often as over-25s (15% vs 29%), although age is not an input. Their actual default rate in the data is also much higher (49% vs 26%), so the model is picking it up through correlated features such as time in job. In production this would be monitored and reviewed, not assumed away.

**A data quirk worth knowing.** In this dataset, "credit with other lenders" looks *safer* than "paying existing credit on time". That's selection bias: those applicants had already been screened by other lenders. The score keeps it, but the API never tells a shopper that paying on time counts against them.

**Reason bullets skip trivial factors.** The text reasons only cite factors that move the log-odds by at least 0.10 (`MATERIALITY_THRESHOLD` in `app/risk.py`), and always keep the single strongest one. The bar chart still shows every top factor, so it stays an accurate picture of the model.

### Dataset quirks & production caveats

- **"No checking account" (`A14`) looks safe.** In the 1994 UCI file, the 394 applicants with no checking account defaulted 11.7% of the time, against 30% overall, and *less* often than applicants with a healthy balance (22.2%), a low balance (39.0%) or an overdrawn one (49.3%). I re-counted this straight from the raw codes (A11 to A14), so it is a property of the dataset, not a bug in the pipeline. A likely, unverified, explanation is that these were established borrowers whose finances sat elsewhere, so "no account on file" is not the same as "no account today". The score keeps the signal, the numbers are in the model card (`dataset_quirks_and_production_caveats`), and the **Strong** preset uses a healthy balance (about 4% estimated risk against the 14% cutoff) so the happy-path explanation reads naturally.
- **Production would not use this field.** A GCC BNPL underwriter would replace it with AECB (UAE) or SIMAH (Saudi Arabia) bureau data, open-banking cash-flow data, and the shopper's own repayment history on the platform.
- **Other quirk:** "credit with other lenders" scoring safer than "paying on time" (see above).

**Limitations.** 1,000 applicants from 1990s Germany is a stand-in. A real BNPL model in the UAE would use credit bureau data (AECB), device and checkout signals, and, most importantly, the customer's own repayment history on the platform. Amounts are used as if they were AED.

## API

Interactive docs at `/docs` once it's running.

| Method | Path | |
|---|---|---|
| `POST` | `/v1/checkout` | Score the shopper and, if approved, create a plan |
| `POST` | `/v1/risk/score` | Decision only, no plan |
| `GET` | `/v1/plans/{id}?as_of=YYYY-MM-DD` | Plan state on any date: statuses, reminders, account pause, bureau flag |
| `POST` | `/v1/plans/{id}/instalments/{n}/pay` | Pay the next instalment |
| `GET` | `/v1/customers/{id}/plans` | All of a customer's plans |
| `GET` | `/model-card` | Model card as a page (`/model-card.json` or `/v1/model` for the raw JSON) |

```bash
curl -s localhost:8000/v1/checkout \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: order-1001' \
  -d '{"customer_id":"c_42","merchant":"Demo Electronics",
       "items":[{"name":"Phone","unit_price":"1999.99"}],
       "profile":{"checking_account":"200_plus","savings":"500_to_1000","employment":"4_to_7y"}}'
```

```json
{
  "status": "approved",
  "order_total": "1999.99", "down_payment": "0.00", "financed_total": "1999.99",
  "decision": {
    "approved": true, "decided_by": "model", "probability_of_default": 0.0515, "threshold": 0.14,
    "reasons": ["Time in current job: 4 to 7 years. This lowers your estimated risk.", "Savings balance: good. This lowers your estimated risk."]
  },
  "plan": {
    "status": "active", "fee_mode": "zero_fee", "collections_stage": "current", "can_shop": true,
    "paid": "500.02", "outstanding": "1499.97",
    "instalments": [
      {"number": 1, "amount": "500.02", "due_date": "2026-12-19", "status": "paid"},
      {"number": 2, "amount": "499.99", "due_date": "2027-01-19", "status": "upcoming"}
    ]
  }
}
```

## Deploy

The `Dockerfile` trains the model at build time, binds to `0.0.0.0` and listens on `$PORT` (default 8000). SQLite is created on first start in `/data` (override with `DATABASE_PATH`; if that folder isn't writable it falls back to the temp directory), so no setup is needed.

- **Render:** push to GitHub, then New > Blueprint. [`render.yaml`](render.yaml) defines a free Docker web service with `/health` as the health check. The free tier has no persistent disk, so demo data resets on each deploy or restart.
- **Railway / Fly.io:** point them at the `Dockerfile`; they provide `$PORT`.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m ml.train
uvicorn app.main:app --reload
pytest -q
```

## Design notes

- **Money is integer fils.** Totals are stored and split as integers, so AED 1,999.99 becomes 500.02 + 3 × 499.99 and never loses or invents a fil.
- **Collections state is computed, not stored.** A plan's state on any date (statuses, reminders, pause, bureau flag, fees in comparison mode) is a pure function of its schedule and payments (`app/installments.py`). That makes "what will this look like next month?" a query, and makes the rules easy to test.
- **Instalments are paid in order**, and each one only once (409 otherwise).
- **Layout:** `app/installments.py` (schedules and fees), `app/risk.py` (scoring and explanations), `app/decision.py` (rules + model), `app/store.py` (SQLite), `app/main.py` (API), `ml/train.py` (training and model card).

## What I'd build next

- Send the reminders for real (SMS, push) and add a hardship flow to reschedule a plan.
- Merchant settlement: pay the merchant the full amount minus a fee on day one.
- Model monitoring: score drift and approval-rate drift by segment, with an alert.
- Replace SQLite with Postgres and move idempotency to a unique constraint.
