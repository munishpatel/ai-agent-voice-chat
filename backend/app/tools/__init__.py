from langchain_core.tools import BaseTool

from app.tools.contract import build_get_contract_status
from app.tools.data import Customer, CustomerData
from app.tools.subscription import build_get_subscription
from app.tools.verify_identity import build_verify_identity


def build_tools(customers: CustomerData) -> list[BaseTool]:
    """Tools the agent can call (graph nodes agent -> tools -> agent)."""
    return [
        build_verify_identity(customers),
        build_get_subscription(customers),
        build_get_contract_status(customers),
    ]


__all__ = [
    "Customer",
    "CustomerData",
    "build_get_contract_status",
    "build_get_subscription",
    "build_tools",
    "build_verify_identity",
]
