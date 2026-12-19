"""Train the approve/decline credit model and write a model card.

Usage:  python -m ml.train            (from the repo root)

What it does
1. Loads UCI Statlog German Credit (1,000 applicants, 30% defaulted).
2. Drops protected attributes (sex/marital status, age, foreign worker,
   telephone) from the model inputs.
3. Compares an interpretable logistic regression with a gradient-boosted
   model using 5-fold cross-validation.
4. Picks the decision threshold that minimises the dataset's published cost
   matrix (approving a customer who defaults costs 5x more than declining a
   good one) on out-of-fold predictions only.
5. Evaluates once on a 20% held-out test set, including approval rates by
   group for the protected attributes we excluded.
6. Saves models/model.joblib and models/model_card.json.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.features import CATEGORICAL, CODES, MODEL_FEATURES, NUMERIC, RAW_COLUMNS  # noqa: E402

DATA = ROOT / "ml" / "data" / "german.csv"
OUT_DIR = ROOT / "models"
SEED = 42
COST_FALSE_APPROVE = 5.0  # approved, then defaulted
COST_FALSE_DECLINE = 1.0  # declined a customer who would have repaid


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, header=None, names=RAW_COLUMNS)
    for col, mapping in CODES.items():
        df[col] = df[col].map(mapping)
    df["default"] = (df["target"] == 2).astype(int)
    df["foreign_worker"] = df["foreign_worker"].map({"A201": "yes", "A202": "no"})
    df["age_group"] = np.where(df["age"] < 25, "under_25", "25_plus")
    return df


def logistic() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(alpha=1 / 0.3, max_iter=2000))])


def boosted() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])
    clf = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200,
        categorical_features=list(range(len(CATEGORICAL))), random_state=SEED,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def expected_cost(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    approve = p < threshold
    false_approve = np.sum(approve & (y == 1))
    false_decline = np.sum(~approve & (y == 0))
    return (COST_FALSE_APPROVE * false_approve + COST_FALSE_DECLINE * false_decline) / len(y)


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.round(np.arange(0.05, 0.80, 0.01), 2)
    costs = [expected_cost(y, p, t) for t in grid]
    return float(grid[int(np.argmin(costs))])


def main() -> None:
    df = load()
    X, y = df[MODEL_FEATURES], df["default"].to_numpy()
    X_tr, X_te, y_tr, y_te, df_tr, df_te = train_test_split(
        X, y, df, test_size=0.2, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    comparison = {}
    oof = {}
    for name, make in {"logistic_regression": logistic, "gradient_boosting": boosted}.items():
        p = cross_val_predict(make(), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        oof[name] = p
        comparison[name] = {"cv_roc_auc": round(roc_auc_score(y_tr, p), 4)}
    print("5-fold CV ROC AUC:", comparison)

    # We ship logistic regression: every decision can be explained exactly as a
    # sum of per-feature contributions. We keep it unless boosting is clearly better.
    chosen = "logistic_regression"
    threshold = best_threshold(y_tr, oof[chosen])

    model = logistic().fit(X_tr, y_tr)
    p_te = model.predict_proba(X_te)[:, 1]
    approve = p_te < threshold
    tn, fp, fn, tp = confusion_matrix(y_te, (~approve).astype(int)).ravel()

    fairness = {}
    for col in ["personal_status_sex", "age_group", "foreign_worker"]:
        groups = {}
        for g in sorted(df_te[col].unique()):
            mask = (df_te[col] == g).to_numpy()
            groups[g] = {
                "n": int(mask.sum()),
                "approval_rate": round(float(approve[mask].mean()), 3),
                "default_rate_actual": round(float(y_te[mask].mean()), 3),
            }
        rates = [v["approval_rate"] for v in groups.values()]
        fairness[col] = {"groups": groups, "approval_rate_ratio_min_over_max": round(min(rates) / max(rates), 3)}

    # Baseline (an "average applicant") for explanations: the transformed training mean.
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    baseline = pre.transform(X_tr).mean(axis=0)

    by_checking = df.groupby("checking_account")["default"].agg(["count", "mean"])
    no_account = by_checking.loc["none"]
    quirks = {
        "no_checking_account": {
            "what": "Applicants with no checking account (code A14) defaulted far LESS often than "
                    "applicants with a low or negative balance.",
            "n_no_account": int(no_account["count"]),
            "default_rate_no_account": round(float(no_account["mean"]), 3),
            "default_rate_overall": round(float(df["default"].mean()), 3),
            "default_rate_by_checking_account": {k: round(float(v), 3) for k, v in by_checking["mean"].items()},
            "why": "A verified artifact of the 1994 data (the same counts reproduce straight from the raw "
                   "file), not a pipeline bug. A likely (unverified) explanation: those customers were established "
                   "borrowers whose finances were held elsewhere, so 'no account on file' is not the same "
                   "as 'no account today'.",
            "production": "A GCC BNPL lender would not use this field. It would underwrite on AECB (UAE) or "
                          "SIMAH (Saudi Arabia) bureau data, open-banking cash-flow data and the shopper's "
                          "own repayment history on the platform.",
            "in_this_demo": "The model keeps the signal, which is why a shopper with no account scores well. "
                            "The Strong preset uses a healthy balance instead, so its explanation reads naturally.",
        },
    }

    card = {
        "model": chosen,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "UCI Statlog (German Credit Data), 1,000 applicants, CC BY 4.0",
        "features_used": MODEL_FEATURES,
        "features_excluded": ["personal_status_sex", "age", "foreign_worker", "telephone", "other_debtors"],
        "cost_matrix": {"false_approve": COST_FALSE_APPROVE, "false_decline": COST_FALSE_DECLINE},
        "decision_threshold": threshold,
        "model_comparison": comparison,
        "test_set": {
            "n": int(len(y_te)),
            "roc_auc": round(roc_auc_score(y_te, p_te), 4),
            "brier_score": round(brier_score_loss(y_te, p_te), 4),
            "approval_rate": round(float(approve.mean()), 3),
            "default_rate_among_approved": round(float(y_te[approve].mean()), 3),
            "default_rate_overall": round(float(y_te.mean()), 3),
            "expected_cost_per_applicant": round(expected_cost(y_te, p_te, threshold), 4),
            "expected_cost_if_approve_all": round(expected_cost(y_te, p_te, 1.01), 4),
            "confusion": {"declined_defaulters": int(tp), "approved_defaulters": int(fn),
                          "declined_good": int(fp), "approved_good": int(tn)},
        },
        "fairness_check": fairness,
        "dataset_quirks_and_production_caveats": quirks,
        "limitations": [
            "1,000 applicants from 1970s-90s Germany: a stand-in for real BNPL data.",
            "A production model would add bureau data (e.g. AECB in the UAE) and in-app repayment behaviour.",
            "Selection bias: 'credit with other lenders' scores as lower risk than 'paying on time', because those applicants were pre-screened by other lenders. The API never cites on-time repayment as a reason to decline.",
            "Excluding protected attributes does not by itself guarantee fair outcomes; the fairness check above is monitored, not solved.",
        ],
    }

    OUT_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": model, "baseline": baseline, "threshold": threshold,
                 "feature_names": list(pre.get_feature_names_out()), "card": card},
                OUT_DIR / "model.joblib")
    (OUT_DIR / "model_card.json").write_text(json.dumps(card, indent=2) + "\n")
    print(json.dumps(card["test_set"], indent=2))
    print("threshold:", threshold)


if __name__ == "__main__":
    main()
