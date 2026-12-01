from langchain_anthropic import ChatAnthropic

from app.core.config import Settings

# Server-side fallback: if Claude declines a request, the API retries it on a
# recommended fallback model within the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def build_chat_model(settings: Settings) -> ChatAnthropic:
    api_key = settings.anthropic_api_key
    return ChatAnthropic(
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        reasoning_effort=settings.llm_effort,
        api_key=api_key.get_secret_value() if api_key else None,
        betas=[FALLBACK_BETA],
        model_kwargs={
            "fallbacks": "default",
            "cache_control": {"type": "ephemeral"},
        },
    )
