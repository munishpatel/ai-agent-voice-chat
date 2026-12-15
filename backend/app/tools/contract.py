import json
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command

from app.tools.data import CustomerData


def build_get_contract_status(customers: CustomerData) -> BaseTool:
    """The get_contract_status tool, reading `customers`.

    Like get_subscription it takes no input from the model: it reads the verified customer
    from the conversation's state. It changes nothing in the state.
    """

    @tool
    async def get_contract_status(runtime: ToolRuntime) -> Command:
        """Look up the verified customer's Enterprise contract: status, term, start and end
        dates, auto-renew, non-renewal notice deadline, whether early termination is
        allowed, grace period and suspension dates, and their customer success manager
        (csm) and account executive. Call it, after verify_identity, for questions about an
        Enterprise contract or an expired, read-only or suspended workspace. Returns
        has_contract false for customers without one (non-Enterprise plans), or error
        not_verified if the customer hasn't been verified yet."""
        customer_id = runtime.state.get("verified_customer_id")
        customer = customers.get(customer_id) if customer_id else None

        if customer is None:
            result: dict[str, Any] = {"error": "not_verified"}
            summary = "Not verified"
        elif customer.tier != "enterprise" or customer.contract is None:
            result = {"has_contract": False}
            summary = "No contract"
        else:
            contract = customer.contract
            # Only the dates that apply to this contract's status.
            result = {"has_contract": True, **contract.model_dump(exclude_none=True)}
            result.pop("contract_id")
            summary = f"Contract {contract.status}, ends {contract.end_date}"

        message = ToolMessage(
            content=json.dumps(result, default=str),  # dates as YYYY-MM-DD
            tool_call_id=runtime.tool_call_id,
            name="get_contract_status",
            artifact={"summary": summary},  # for the tool_end event; not sent to the model
        )
        return Command(update={"messages": [message]})

    return get_contract_status
