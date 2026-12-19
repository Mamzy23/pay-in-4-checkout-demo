import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]

if not (ROOT / "models" / "model.joblib").exists():
    subprocess.run([sys.executable, "-m", "ml.train"], cwd=ROOT, check=True)

from app.main import app  # noqa: E402
from app.risk import get_model  # noqa: E402
from app.store import Store  # noqa: E402

STRONG = {"checking_account": "none", "credit_history": "existing_paid_on_time", "savings": "500_to_1000",
          "employment": "4_to_7y", "property": "real_estate", "housing": "own", "installment_rate": 2}
RISKY = {"checking_account": "negative", "credit_history": "no_credits_or_all_paid", "savings": "under_100",
         "employment": "under_1y", "property": "none_or_unknown", "housing": "rent", "installment_rate": 4,
         "other_installment_plans": "bank", "purpose": "education"}


@pytest.fixture
def store():
    return Store(":memory:")


@pytest.fixture
def model():
    return get_model()


@pytest.fixture
def client(store):
    app.state.store = store
    with TestClient(app) as c:
        yield c
    del app.state.store
