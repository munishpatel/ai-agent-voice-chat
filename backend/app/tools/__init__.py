from langchain_core.tools import BaseTool

# Tools the agent can call (graph nodes agent -> tools -> agent). None yet: with an empty
# list the model is called without tools and every turn ends after one agent step.
TOOLS: list[BaseTool] = []

__all__ = ["TOOLS"]
