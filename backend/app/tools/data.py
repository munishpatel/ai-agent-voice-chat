"""The mock customer records (brightwave-kb/data/customers.json) the tools read."""

import json
from datetime import date
from pathlib import Path
from typing import Literal

import anyio
from pydantic import BaseModel

from app.rag import Tier

# brightwave-kb/data/customers.json in this repository.
CUSTOMERS_FILE = Path(__file__).resolve().parents[3] / "brightwave-kb" / "data" / "customers.json"
# The date the tools treat as today: the mock customer data is set on this date.
MOCK_NOW = date(2026, 12, 1)


class Subscription(BaseModel):
    status: str  # active, trialing, past_due, suspended, read_only, cancelled...
    billing_interval: Literal["monthly", "annual"] | None  # None on Free and trials
    seats: int
    current_period_end: date | None
    auto_renew: bool
    cancel_at_period_end: bool


class Charge(BaseModel):
    charge_id: str
    date: date
    amount: float
    status: str  # paid, failed...
    failure_reason: str | None = None


class Contract(BaseModel):
    """An Enterprise contract. The dates that don't apply to its status are None."""

    contract_id: str
    status: str  # active, expired...
    term_months: int
    start_date: date
    end_date: date
    auto_renew: bool
    non_renewal_notice_deadline: date | None = None
    early_termination_allowed: bool
    grace_period_ended: date | None = None
    suspension_date: date | None = None
    csm: str  # customer success manager
    account_executive: str


class Customer(BaseModel):
    """One customer record. Fields the tools don't use yet are ignored."""

    customer_id: str
    name: str
    email: str
    phone_last4: str
    role: str
    workspace: str
    tier: Tier
    subscription: Subscription
    recent_charges: list[Charge]
    contract: Contract | None


class CustomerData:
    """The customer records, loaded once at startup and read by the tools."""

    def __init__(self, customers: list[Customer]) -> None:
        self._customers = customers

    @classmethod
    async def load(cls, path: Path = CUSTOMERS_FILE) -> "CustomerData":
        raw = json.loads(await anyio.Path(path).read_text())
        return cls([Customer.model_validate(record) for record in raw["customers"]])

    def get(self, customer_id: str) -> Customer | None:
        return next((c for c in self._customers if c.customer_id == customer_id), None)

    def find(self, email: str, phone_last4: str) -> Customer | None:
        """The customer whose email AND phone last 4 digits both match, if any."""
        email = email.strip().casefold()
        phone_last4 = phone_last4.strip()
        for customer in self._customers:
            if customer.email.casefold() == email and customer.phone_last4 == phone_last4:
                return customer
        return None
