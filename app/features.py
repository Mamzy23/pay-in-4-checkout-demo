"""Feature definitions shared by training and serving.

The model is trained on the UCI Statlog (German Credit) dataset. The raw file
uses codes such as ``A11``; we translate them into readable values so the API,
the model and the explanations all speak the same language.

Protected or proxy attributes (personal status/sex, age, foreign worker,
telephone) are deliberately NOT used as model inputs. They are only kept by the
training script to run a fairness check on the held-out set.
"""

RAW_COLUMNS = [
    "checking_account", "duration_months", "credit_history", "purpose", "amount",
    "savings", "employment", "installment_rate", "personal_status_sex",
    "other_debtors", "residence_years", "property", "age",
    "other_installment_plans", "housing", "existing_credits", "job",
    "dependents", "telephone", "foreign_worker", "target",
]

CODES = {
    "checking_account": {
        "A11": "negative", "A12": "0_to_200", "A13": "200_plus", "A14": "none",
    },
    "credit_history": {
        "A30": "no_credits_or_all_paid", "A31": "all_paid_at_this_bank",
        "A32": "existing_paid_on_time", "A33": "past_delays",
        "A34": "critical_or_other_credits",
    },
    "purpose": {
        "A40": "car_new", "A41": "car_used", "A42": "furniture",
        "A43": "electronics", "A44": "appliances", "A45": "repairs",
        "A46": "education", "A47": "travel", "A48": "retraining",
        "A49": "business", "A410": "other",
    },
    "savings": {
        "A61": "under_100", "A62": "100_to_500", "A63": "500_to_1000",
        "A64": "1000_plus", "A65": "none_or_unknown",
    },
    "employment": {
        "A71": "unemployed", "A72": "under_1y", "A73": "1_to_4y",
        "A74": "4_to_7y", "A75": "7y_plus",
    },
    "personal_status_sex": {
        "A91": "male", "A92": "female", "A93": "male", "A94": "male", "A95": "female",
    },
    "property": {
        "A121": "real_estate", "A122": "savings_or_insurance",
        "A123": "car_or_other", "A124": "none_or_unknown",
    },
    "other_installment_plans": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "free"},
    "job": {
        "A171": "unemployed_nonresident", "A172": "unskilled",
        "A173": "skilled", "A174": "highly_skilled",
    },
}

CATEGORICAL = [
    "checking_account", "credit_history", "purpose", "savings", "employment",
    "property", "other_installment_plans", "housing", "job",
]
NUMERIC = [
    "duration_months", "amount", "installment_rate", "residence_years",
    "existing_credits", "dependents",
]
MODEL_FEATURES = CATEGORICAL + NUMERIC

# Kept out of the model on purpose; used only for the fairness report.
PROTECTED = ["personal_status_sex", "age", "foreign_worker", "telephone"]

# Plain-language wording used in decision reasons (like an adverse-action notice).
FEATURE_LABELS = {
    "checking_account": "current account balance",
    "credit_history": "repayment history",
    "purpose": "type of purchase",
    "savings": "savings balance",
    "employment": "time in current job",
    "property": "assets held",
    "other_installment_plans": "other instalment plans",
    "housing": "housing situation",
    "job": "employment type",
    "duration_months": "repayment period",
    "amount": "order amount",
    "installment_rate": "instalments as a share of income",
    "residence_years": "time at current address",
    "existing_credits": "number of existing credit lines",
    "dependents": "number of dependents",
}

# How categorical values read in a sentence shown to the customer.
VALUE_LABELS = {
    "checking_account": {"negative": "overdrawn", "0_to_200": "low", "200_plus": "healthy",
                         "none": "no current account on file"},
    "credit_history": {"no_credits_or_all_paid": "no credit history", "all_paid_at_this_bank": "all paid at one lender",
                       "existing_paid_on_time": "paying on time", "past_delays": "some late payments",
                       "critical_or_other_credits": "credit with other lenders"},
    "savings": {"under_100": "low", "100_to_500": "modest", "500_to_1000": "good", "1000_plus": "strong",
                "none_or_unknown": "not shared"},
    "employment": {"unemployed": "not employed", "under_1y": "under 1 year", "1_to_4y": "1 to 4 years",
                   "4_to_7y": "4 to 7 years", "7y_plus": "7+ years"},
    "property": {"real_estate": "property owner", "savings_or_insurance": "savings or insurance",
                 "car_or_other": "car or other", "none_or_unknown": "none on file"},
    "other_installment_plans": {"bank": "with a bank", "stores": "with stores", "none": "none"},
    "housing": {"rent": "renting", "own": "homeowner", "free": "living rent-free"},
    "job": {"unemployed_nonresident": "not employed", "unskilled": "unskilled", "skilled": "skilled",
            "highly_skilled": "highly skilled or self-employed"},
}


def display_value(feature: str, value) -> str:
    if feature == "amount":
        return f"AED {value:,.2f}"
    if feature == "duration_months":
        return f"{value} months"
    if feature == "installment_rate":
        return f"{value} of 4"
    return str(VALUE_LABELS.get(feature, {}).get(value, str(value).replace("_", " ")))
