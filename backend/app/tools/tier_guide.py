import json
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command

from app.rag import Retriever


def build_get_tier_guide(retriever: Retriever) -> BaseTool:
    """The get_tier_guide tool, searching the plan guide for the conversation's tier.

    The tier comes from the state (set by get_subscription), never from the model, so a
    customer only ever gets the guide for their own plan.
    """

    @tool
    async def get_tier_guide(
        topic: Annotated[str, "What the customer wants help with, e.g. 'inviting my team'."],
        runtime: ToolRuntime,
    ) -> Command:
        """Search the guide for the customer's own plan: setup steps, how to use the plan's
        features, its limits and how to get support on it. Call it for setup help or "how
        do I use my plan" questions, after get_subscription. Returns excerpts with doc_id
        and section to cite, or error tier_unknown if the subscription hasn't been looked
        up yet."""
        tier = runtime.state.get("tier")

        if tier is None:
            result: dict[str, Any] = {
                "error": "tier_unknown",
                "message": "Look up the customer's subscription with get_subscription first.",
            }
            artifact: dict[str, Any] = {"summary": "Plan unknown"}
        else:
            guides = await retriever.retrieve_tier_guide(topic, tier)
            excerpts = [
                {"doc_id": doc.doc_id, "section": doc.section, "content": doc.content}
                for doc in guides
            ]
            result = {"tier": tier, "excerpts": excerpts}
            artifact = {
                "summary": f"{len(guides)} {tier} guide excerpts",
                # Shown as citation events and kept with the reply.
                "citations": [
                    {"doc_id": doc.doc_id, "section": doc.section, "score": doc.score}
                    for doc in guides
                ],
            }

        message = ToolMessage(
            content=json.dumps(result),
            tool_call_id=runtime.tool_call_id,
            name="get_tier_guide",
            artifact=artifact,  # not sent to the model
        )
        return Command(update={"messages": [message]})

    return get_tier_guide
