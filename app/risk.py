"""Real-time credit risk scoring with exact, per-feature explanations.

The model is a logistic regression, so the log-odds of default is a sum:

    logit(p) = intercept + sum_j w_j * x_j

For every decision we report each feature's contribution relative to the
average training applicant, w_j * (x_j - mean_j), grouped back to the
original input (one-hot columns are summed). The contributions add up exactly
to the difference between this applicant's log-odds and the average
applicant's, so the explanation is the model, not an approximation of it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.features import CATEGORICAL, FEATURE_LABELS, MODEL_FEATURES, display_value

PRODUCT_FEATURES = {"duration_months"}
# Values that the model scores as slightly riskier than average only because of
# selection bias in the 1990s data (applicants with credit elsewhere had already
# been screened by other lenders). Telling a shopper that paying on time counts
# against them would be wrong and useless, so these are never cited as a reason
# to decline. They still count in the score; see the README.
NEVER_CITE_AS_RISK = {("credit_history", "existing_paid_on_time"), ("credit_history", "all_paid_at_this_bank")}
# A contribution smaller than this (log-odds points) is too small to be worth a
# sentence to the shopper. It still counts in the score and still shows in the
# bar chart, which must stay an accurate picture of the model.
MATERIALITY_THRESHOLD = 0.10
# The counter-offer is the highest amount whose risk stays this far below the cutoff, so it never
# displays as "14.0%" next to "approve below 14%" (0.1% = one displayed decimal).
COUNTER_OFFER_MARGIN = 0.001
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"


@dataclass(frozen=True)
class Contribution:
    feature: str
    value: object
    impact: float  # log-odds points; positive pushes towards decline

    @property
    def reason(self) -> str:
        label = FEATURE_LABELS[self.feature]
        direction = "raises" if self.impact > 0 else "lowers"
        return f"{label[0].upper()}{label[1:]}: {display_value(self.feature, self.value)}. This {direction} your estimated risk."


@dataclass(frozen=True)
class Score:
    probability_of_default: float
    threshold: float
    approved: bool
    contributions: list[Contribution]

    def _customer_facing(self) -> list[Contribution]:
        # The repayment period is set by the product (pay in 4), not by the shopper,
        # so it is part of the score but never offered as a reason.
        return [c for c in self.contributions if c.feature not in PRODUCT_FEATURES]

    @property
    def top_risk_factors(self) -> list[Contribution]:
        return [c for c in self._customer_facing()
                if c.impact > 0 and (c.feature, c.value) not in NEVER_CITE_AS_RISK][:3]

    @property
    def top_strengths(self) -> list[Contribution]:
        return [c for c in sorted(self._customer_facing(), key=lambda c: c.impact) if c.impact < 0][:3]

    @property
    def reason_risk_factors(self) -> list[Contribution]:
        """Risk factors worth a sentence (see MATERIALITY_THRESHOLD). The chart uses top_risk_factors."""
        return material(self.top_risk_factors)

    @property
    def reason_strengths(self) -> list[Contribution]:
        return material(self.top_strengths)


def material(items: list[Contribution], threshold: float = MATERIALITY_THRESHOLD) -> list[Contribution]:
    """Drop near-zero contributions from the text reasons, but always keep the top one.

    ``items`` must already be ordered strongest first.
    """
    kept = [c for c in items if abs(c.impact) >= threshold]
    return kept or items[:1]


class RiskModel:
    def __init__(self, bundle: dict):
        self.pipeline = bundle["pipeline"]
        self.pre = self.pipeline.named_steps["pre"]
        self.clf = self.pipeline.named_steps["clf"]
        self.baseline = np.asarray(bundle["baseline"])
        self.threshold = float(bundle["threshold"])
        self.card = bundle["card"]
        names = bundle["feature_names"]
        # Map each transformed column back to the raw input it came from.
        self.column_owner = [self._owner(n) for n in names]

    @staticmethod
    def _owner(transformed_name: str) -> str:
        _, rest = transformed_name.split("__", 1)
        if rest in MODEL_FEATURES:
            return rest
        for feature in CATEGORICAL:
            if rest.startswith(feature + "_"):
                return feature
        raise ValueError(f"Cannot map column {transformed_name}")

    def score(self, applicant: dict) -> Score:
        row = pd.DataFrame([{f: applicant[f] for f in MODEL_FEATURES}])
        x = self.pre.transform(row)[0]
        weights = self.clf.coef_[0]
        logit = float(self.clf.intercept_[0] + weights @ x)
        p = 1.0 / (1.0 + math.exp(-logit))

        per_feature: dict[str, float] = {}
        for owner, w, xi, mi in zip(self.column_owner, weights, x, self.baseline):
            per_feature[owner] = per_feature.get(owner, 0.0) + float(w * (xi - mi))
        contributions = sorted(
            (Contribution(f, applicant[f], round(v, 4)) for f, v in per_feature.items()),
            key=lambda c: c.impact, reverse=True,
        )
        return Score(round(p, 4), self.threshold, p < self.threshold, contributions)

    def max_approvable_amount(self, applicant: dict, floor: float = 100.0) -> float | None:
        """Largest order amount (to the nearest 10) this applicant would be approved for,
        with the risk at least COUNTER_OFFER_MARGIN below the cutoff.

        Risk rises with amount in this model, so a binary search is enough.
        Returns None if even the floor amount would be declined.
        """
        def ok(amount: float) -> bool:
            s = self.score({**applicant, "amount": amount})
            return s.approved and s.probability_of_default < self.threshold - COUNTER_OFFER_MARGIN

        if not ok(floor):
            return None
        lo, hi = floor, float(applicant["amount"])
        if ok(hi):
            return hi
        while hi - lo > 10:
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        return math.floor(lo / 10) * 10


@lru_cache(maxsize=1)
def get_model() -> RiskModel:
    if not MODEL_PATH.exists():
        raise RuntimeError("models/model.joblib not found. Run `python -m ml.train` first.")
    return RiskModel(joblib.load(MODEL_PATH))
