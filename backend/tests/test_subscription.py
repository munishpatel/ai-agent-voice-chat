import asyncio

from langchain_core.messages import AIMessage, ToolMessage

from app.tools import CustomerData
from tests.conftest import ToolCallingModel, make_message
from tests.test_verify_identity import (
    EMAIL,
    PHONE,
    make_orchestrator,
    state_of,
    tool_results,
    verify_call,
)

# Priya Nair (C-1001) in brightwave-kb/data/customers.json.
PRIYA_SUBSCRIPTION = {
    "tier": "pro",
    "status": "active",
    "billing_interval": "annual",
    "seats": 8,
    "current_period_end": "2027-02-14",
    "auto_renew": True,
    "cancel_at_period_end": False,
    "recent_charges": [
        {"charge_id": "ch_9001", "date": "2026-02-14", "amount": 960.0, "status": "paid"}
    ],
    "role": "owner",
}


def subscription_call(call_id: str = "sub-1") -> AIMessage:
    return AIMessage(
        content=[],
        tool_calls=[{"name": "get_subscription", "args": {}, "id": call_id, "type": "tool_call"}],
        response_metadata={"model_name": "claude-haiku-5-5", "stop_reason": "tool_use"},
    )


def test_verified_customer_gets_their_subscription_and_tier_is_stored(
    customers: CustomerData,
) -> None:
    llm = ToolCallingModel(
        responses=[
            verify_call(EMAIL, PHONE),
            make_message("You're verified."),
            subscription_call(),
            make_message("You're on Pro, billed annually."),
        ]
    )
    orchestrator = make_orchestrator(llm, customers)

    asyncio.run(orchestrator.run("What plan am I on?", "c1"))
    assert state_of(orchestrator, "c1").get("tier") is None  # verified, not looked up yet
    # Next turn: the tool reads the verification from the state, not from the model.
    result = asyncio.run(orchestrator.run("And my renewal?", "c1"))

    assert result.reply == "You're on Pro, billed annually."
    assert tool_results(orchestrator, "c1")[1] == PRIYA_SUBSCRIPTION
    assert state_of(orchestrator, "c1")["tier"] == "pro"


def test_unverified_customer_gets_not_verified(customers: CustomerData) -> None:
    llm = ToolCallingModel(
        responses=[
            subscription_call(),
            make_message("Please share your account email and the last 4 phone digits."),
        ]
    )
    orchestrator = make_orchestrator(llm, customers)

    asyncio.run(orchestrator.run("What plan am I on?", "c1"))

    assert tool_results(orchestrator, "c1") == [{"error": "not_verified"}]
    assert state_of(orchestrator, "c1").get("tier") is None
    # The model sees the error, so it can ask the customer to verify.
    assert isinstance(llm.requests[1][-1], ToolMessage)
