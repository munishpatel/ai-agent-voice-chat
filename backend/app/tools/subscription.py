import json
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command

from app.tools.data import CustomerData


def build_get_subscription(customers: CustomerData) -> BaseTool:
    """The get_subscription tool, reading `customers`.

    It takes no input from the model: it reads the verified customer from the
    conversation's state, so it can only ever return that customer's subscription. It
    stores their tier in the state (via a Command) for retrieval and the plan guides.
    """

    @tool
    async def get_subscription(runtime: ToolRuntime) -> Command:
        """Look up the verified customer's subscription: plan (tier), status, billing
        interval, seats, current period end, auto-renew, cancel at period end, recent
        charges and their role in the workspace. Call it for questions about the
        customer's own plan, billing, renewal, seats or charges, after verify_identity.
        Returns error not_verified if the customer hasn't been verified yet."""
        customer_id = runtime.state.get("verified_customer_id")
        customer = customers.get(customer_id) if customer_id else None
        update: dict[str, Any] = {}

        if customer is None:
            result: dict[str, Any] = {"error": "not_verified"}
            summary = "Not verified"
        else:
            subscription = customer.subscription
            result = {
                "tier": customer.tier,
                "status": subscription.status,
                "billing_interval": subscription.billing_interval,
                "seats": subscription.seats,
                "current_period_end": subscription.current_period_end,
                "auto_renew": subscription.auto_renew,
                "cancel_at_period_end": subscription.cancel_at_period_end,
                "recent_charges": [
                    charge.model_dump(exclude_none=True) for charge in customer.recent_charges
                ],
                "role": customer.role,
            }
            summary = f"{customer.tier.capitalize()} plan, {subscription.status}"
            update["tier"] = customer.tier

        message = ToolMessage(
            content=json.dumps(result, default=str),  # dates as YYYY-MM-DD
            tool_call_id=runtime.tool_call_id,
            name="get_subscription",
            artifact={"summary": summary},  # for the tool_end event; not sent to the model
        )
        return Command(update={**update, "messages": [message]})

    return get_subscription
