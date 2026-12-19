"""SQLite persistence for plans and idempotency keys.

Kept deliberately small: one table for plans (the schedule is stored as JSON
because it is always read and written as a whole) and one for idempotency
keys so a retried checkout never creates a second plan or charges twice.
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import uuid
from dataclasses import dataclass
from datetime import date

from app.installments import Cadence, FeeMode, Instalment

SCHEMA = """
CREATE TABLE IF NOT EXISTS plans (
    plan_id      TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL,
    merchant     TEXT NOT NULL,
    currency     TEXT NOT NULL,
    cadence      TEXT NOT NULL,
    created_on   TEXT NOT NULL,
    schedule     TEXT NOT NULL,
    fee_mode     TEXT NOT NULL DEFAULT 'zero_fee'
);
CREATE INDEX IF NOT EXISTS plans_by_customer ON plans (customer_id);
CREATE TABLE IF NOT EXISTS idempotency (
    key          TEXT PRIMARY KEY,
    request_hash TEXT NOT NULL,
    response     TEXT NOT NULL
);
"""


@dataclass
class Plan:
    plan_id: str
    customer_id: str
    merchant: str
    currency: str
    cadence: Cadence
    created_on: date
    schedule: list[Instalment]
    fee_mode: FeeMode = FeeMode.ZERO_FEE
    down_payment_minor: int = 0   # paid upfront at checkout, outside the 4 instalments


def _dump(schedule: list[Instalment]) -> str:
    return json.dumps([
        {"number": i.number, "amount_minor": i.amount_minor, "due_date": i.due_date.isoformat(),
         "paid_on": i.paid_on.isoformat() if i.paid_on else None}
        for i in schedule
    ])


def _load(raw: str) -> list[Instalment]:
    return [
        Instalment(number=d["number"], amount_minor=d["amount_minor"],
                   due_date=date.fromisoformat(d["due_date"]),
                   paid_on=date.fromisoformat(d["paid_on"]) if d["paid_on"] else None)
        for d in json.loads(raw)
    ]


class Store:
    def __init__(self, path: str | None = None):
        self.path = path or os.environ.get("DATABASE_PATH", "pay_in_4.db")
        self._lock = threading.Lock()
        self._conn = self._open(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._add_missing_columns()

    @staticmethod
    def _open(path: str) -> sqlite3.Connection:
        """Open the database, creating its folder on a cold boot. If the folder can't be written
        (a read-only image, a platform without a volume), fall back to the temp directory so the app still starts."""
        if path != ":memory:":
            try:
                folder = os.path.dirname(os.path.abspath(path))
                os.makedirs(folder, exist_ok=True)
                return sqlite3.connect(path, check_same_thread=False)
            except (OSError, sqlite3.OperationalError):
                path = os.path.join(tempfile.gettempdir(), "pay_in_4.db")
        return sqlite3.connect(path, check_same_thread=False)

    def _add_missing_columns(self) -> None:
        """Tiny migration for databases created before a column existed."""
        have = {r["name"] for r in self._conn.execute("PRAGMA table_info(plans)")}
        if "down_payment_minor" not in have:
            with self._conn:
                self._conn.execute("ALTER TABLE plans ADD COLUMN down_payment_minor INTEGER NOT NULL DEFAULT 0")

    def _row_to_plan(self, row: sqlite3.Row) -> Plan:
        return Plan(row["plan_id"], row["customer_id"], row["merchant"], row["currency"],
                    Cadence(row["cadence"]), date.fromisoformat(row["created_on"]),
                    _load(row["schedule"]), FeeMode(row["fee_mode"]), row["down_payment_minor"])

    def create_plan(self, customer_id: str, merchant: str, currency: str, cadence: Cadence,
                    created_on: date, schedule: list[Instalment],
                    fee_mode: FeeMode = FeeMode.ZERO_FEE, down_payment_minor: int = 0) -> Plan:
        plan = Plan(f"plan_{uuid.uuid4().hex[:16]}", customer_id, merchant, currency, cadence,
                    created_on, schedule, fee_mode, down_payment_minor)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO plans (plan_id, customer_id, merchant, currency, cadence, created_on, schedule, fee_mode,"
                " down_payment_minor) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (plan.plan_id, customer_id, merchant, currency, cadence.value,
                 created_on.isoformat(), _dump(schedule), fee_mode.value, down_payment_minor),
            )
        return plan

    def get_plan(self, plan_id: str) -> Plan | None:
        row = self._conn.execute("SELECT * FROM plans WHERE plan_id = ?", (plan_id,)).fetchone()
        return self._row_to_plan(row) if row else None

    def plans_for_customer(self, customer_id: str) -> list[Plan]:
        rows = self._conn.execute(
            "SELECT * FROM plans WHERE customer_id = ? ORDER BY created_on", (customer_id,)
        ).fetchall()
        return [self._row_to_plan(r) for r in rows]

    def save_schedule(self, plan: Plan) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE plans SET schedule = ? WHERE plan_id = ?",
                               (_dump(plan.schedule), plan.plan_id))

    def get_idempotent(self, key: str) -> tuple[str, dict] | None:
        row = self._conn.execute(
            "SELECT request_hash, response FROM idempotency WHERE key = ?", (key,)
        ).fetchone()
        return (row["request_hash"], json.loads(row["response"])) if row else None

    def put_idempotent(self, key: str, request_hash: str, response: dict) -> None:
        with self._lock, self._conn:
            self._conn.execute("INSERT OR IGNORE INTO idempotency VALUES (?, ?, ?)",
                               (key, request_hash, json.dumps(response, default=str)))
