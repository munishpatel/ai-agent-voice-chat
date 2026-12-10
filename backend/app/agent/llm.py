from langchain_anthropic import ChatAnthropic

from app.core.config import Settings

LLM_MAX_TOKENS = 16000
# The rewrite is one short question, so it gets a small, fast call. Thinking is off and
# effort is low; the API no longer accepts temperature (anthropic 2.x removed it).
REWRITE_MAX_TOKENS = 100
# After this many seconds the rewrite is abandoned and retrieval uses the message as is.
REWRITE_TIMEOUT_SECONDS = 3.0


def build_chat_model(settings: Settings) -> ChatAnthropic:
    api_key = settings.anthropic_api_key
    return ChatAnthropic(
        model=settings.llm_model,
        max_tokens=LLM_MAX_TOKENS,
        reasoning_effort=settings.llm_effort,
        api_key=api_key.get_secret_value() if api_key else None,
        model_kwargs={
            "cache_control": {"type": "ephemeral"},
        },
    )


def build_rewrite_model(settings: Settings) -> ChatAnthropic:
    """The model that rewrites follow-ups into standalone questions (graph node rewrite_query)."""
    api_key = settings.anthropic_api_key
    return ChatAnthropic(
        model=settings.llm_model,
        max_tokens=REWRITE_MAX_TOKENS,
        thinking={"type": "disabled"},
        reasoning_effort="low",
        timeout=REWRITE_TIMEOUT_SECONDS,
        # No retries: a slow or failed rewrite falls back to the original message.
        max_retries=0,
        api_key=api_key.get_secret_value() if api_key else None,
    )
