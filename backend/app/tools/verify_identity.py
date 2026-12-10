import json
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command

from app.tools.data import CustomerData

# Failed attempts per conversation before verification is locked.
MAX_FAILED_VERIFICATIONS = 2


def build_verify_identity(customers: CustomerData) -> BaseTool:
    """The verify_identity tool, reading `customers`.

    It updates the conversation's state (verified_customer_id, failed_verifications)
    through a Command, so the checkpointer keeps both across turns and channels.
    """

    @tool
    async def verify_identity(
        email: Annotated[str, "The email address of the customer's Brightwave account."],
        phone_last4: Annotated[str, "The last 4 digits of the phone number on the account."],
        runtime: ToolRuntime,
    ) -> Command:
        """Verify the customer's identity. Call it before helping with anything specific to
        their account, with the details the customer gave. Returns verified true with the
        customer's details, or verified false. locked true means too many failed attempts:
        stop verifying and offer a handover to a person."""
        failed = runtime.state.get("failed_verifications", 0)
        update: dict[str, Any] = {}

        if failed >= MAX_FAILED_VERIFICATIONS:
            # Locked: the details aren't checked at all.
            result: dict[str, Any] = {"verified": False, "locked": True}
            summary = "Verification locked"
        elif (customer := customers.find(email, phone_last4)) is not None:
            result = {
                "verified": True,
                "customer_id": customer.customer_id,
                "name": customer.name,
                "role": customer.role,
                "workspace": customer.workspace,
            }
            summary = "Identity verified"
            update["verified_customer_id"] = customer.customer_id
        else:
            # The same result whichever detail was wrong, so it can't be revealed.
            failed += 1
            update["failed_verifications"] = failed
            result = {"verified": False}
            summary = "Details didn't match"
            if failed >= MAX_FAILED_VERIFICATIONS:
                result["locked"] = True
                summary = "Verification locked"

        message = ToolMessage(
            content=json.dumps(result),
            tool_call_id=runtime.tool_call_id,
            name="verify_identity",
            artifact={"summary": summary},  # for the tool_end event; not sent to the model
        )
        return Command(update={**update, "messages": [message]})

    return verify_identity
