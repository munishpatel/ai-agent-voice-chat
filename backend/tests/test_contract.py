import asyncio

import pytest
from langchain_core.messages import AIMessage

from app.tools import CustomerData
from tests.conftest import ToolCallingModel, make_message
from tests.test_verify_identity import EMAIL, PHONE, make_orchestrator, tool_results, verify_call

# Records in brightwave-kb/data/customers.json.
MERIDIAN = ("daniel.okafor@meridian-corp.example", "9034")  # C-1004, Enterprise, active
ORBIT = ("hiro.tanaka@orbitlogistics.example", "7745")  # C-1006, Enterprise, expired
PRIYA = (EMAIL, PHONE)  # C-1001, Pro

ACTIVE_CONTRACT = {
    "has_contract": True,
    "status": "active",
    "term_months": 24,
    "start_date": "2025-09-01",
    "end_date": "2027-08-31",
    "auto_renew": True,
    "non_renewal_notice_deadline": "2027-07-02",
    "early_termination_allowed": False,
    "csm": "Rhea Collins",
    "account_executive": "Tomas Brandt",
}
EXPIRED_CONTRACT = {
    "has_contract": True,
    "status": "expired",
    "term_months": 24,
    "start_date": "2024-11-01",
    "end_date": "2026-10-31",
    "auto_renew": False,
    "early_termination_allowed": False,
    "grace_period_ended": "2026-11-30",
    "suspension_date": "2026-12-30",
    "csm": "Ivan Mora",
    "account_executive": "Tomas Brandt",
}


def contract_call() -> AIMessage:
    return AIMessage(
        content=[],
        tool_calls=[{"name": "get_contract_status", "args": {}, "id": "ct-1", "type": "tool_call"}],
        response_metadata={"model_name": "claude-haiku-5-5", "stop_reason": "tool_use"},
    )


@pytest.mark.parametrize(
    ("credentials", "expected"),
    [(MERIDIAN, ACTIVE_CONTRACT), (ORBIT, EXPIRED_CONTRACT), (PRIYA, {"has_contract": False})],
    ids=["enterprise-active", "enterprise-expired", "non-enterprise"],
)
def test_contract_status_of_the_verified_customer(
    customers: CustomerData, credentials: tuple[str, str], expected: dict
) -> None:
    llm = ToolCallingModel(
        responses=[verify_call(*credentials), contract_call(), make_message("Here it is.")]
    )
    orchestrator = make_orchestrator(llm, customers)

    asyncio.run(orchestrator.run("What's the status of our contract?", "c1"))

    verified, contract = tool_results(orchestrator, "c1")
    assert verified["verified"] is True
    assert contract == expected
